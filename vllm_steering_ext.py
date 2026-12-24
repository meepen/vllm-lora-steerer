"""Model-agnostic vLLM worker_extension_cls plugin for live Steering LoRA compilation.

Supports Gemma 2/3, Glimmer, Qwen 2/3, Llama, Mistral, and other dense & MoE vLLM Transformers:
  - Auto-detects decoder layers & optimal ~65-72% steering depth
  - Auto-detects post_feedforward_layernorm (Gemma/Glimmer sandwich norm) vs direct residual add (Llama/Qwen/Mistral)
  - Auto-detects PEFT weight prefix from the model's hf_to_vllm_mapper
  - Handles TP=1 and TP>1 RowParallelLinear sharding cleanly
  - Isolates capture tokens strictly via X-Request-Id + input_batch.query_start_loc_np
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)


def _apply_post_ffn_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, gemma_offset: bool) -> torch.Tensor:
    if weight is None:
        return x.float()
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    scale = (1.0 + weight.float()) if gemma_offset else weight.float()
    return (xf * inv) * scale


def _gram_schmidt_clean(v: torch.Tensor, basis_vecs: list[torch.Tensor]) -> tuple[torch.Tensor, float]:
    if not basis_vecs:
        return v.float(), 0.0
    M = torch.stack([b.float() for b in basis_vecs], dim=0)
    M = M - M.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(M, full_matrices=False)
    if S.numel() == 0 or S.max() <= 1e-8:
        return v.float(), 0.0
    U = Vh[S > (S.max() * 1e-4)]
    vf = v.float()
    proj = (vf @ U.T) @ U
    v_clean = vf - proj
    rem = float((proj.norm() / vf.norm().clamp(min=1e-8)).item())
    return v_clean, rem


def _is_lora_wrapped(mod) -> bool:
    return "lora" in type(mod).__name__.lower() or hasattr(mod, "base_layer")


def _norm_preserving_add(h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    orig_n = h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    h_new = h + delta
    new_n = h_new.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return h_new * (orig_n / new_n)


class SteeringWorkerExtension:
    """Mixin loaded onto each vLLM GPUWorker via --worker-extension-cls."""

    def _steering_init_state(self):
        if not hasattr(self, "_steer_hooks"):
            self._steer_hooks = []
            self._steer_bucket = None
            self._steer_tag = None
            self._steer_active_slices = []
            self._steer_layers = self._default_target_layers()
            self._steer_res = {}        # bucket -> {layer: [vec_cpu, ...]}
            self._steer_mlp_x = {}      # layer -> [tensor_cpu_local_shard, ...]
            self._steer_mlp_y = {}      # layer -> [tensor_cpu_allreduced, ...]
            self._steer_capture_mlp = False
            self._steer_neutral_cache = None  # {layer: (X_full_cpu, Y_raw_cpu, norm_w_cpu|None, eps, gemma_offset)}
            self._steer_neg_mean = None       # {layer: vec_cpu}
            self._steer_prot_vecs = None      # {layer: [vec_cpu, ...]}

    def _get_decoder_model(self):
        m = self.model_runner.model
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model
        if hasattr(m, "language_model") and hasattr(m.language_model, "model") and hasattr(m.language_model.model, "layers"):
            return m.language_model.model
        if hasattr(m, "transformer") and hasattr(m.transformer, "h"):
            return m.transformer
        raise RuntimeError(f"Cannot locate decoder layers on {type(m)}")

    def _get_decoder_layers(self):
        dm = self._get_decoder_model()
        return dm.layers if hasattr(dm, "layers") else dm.h

    def _default_target_layers(self) -> list[int]:
        n = len(self._get_decoder_layers())
        count = min(4, max(1, n))
        start = max(0, min(n - count, round(n * 0.654)))
        return list(range(start, start + count))

    def _get_target_proj(self, layer_mod):
        """Locate the best dense, vLLM-LoRA-wrapped residual-writing projection on `layer_mod`.

        Priority:
          1. Dense MLP down projection (Gemma, Glimmer, Llama, Qwen-dense, Mistral)
          2. MoE dense shared expert down projection (DeepSeek-V2/V3, GLM-4.5-MoE, GraniteMoeShared)
          3. Universal attention output projection `self_attn.o_proj` (all MoEs: Mixtral, Qwen3-MoE, GraniteMoe, etc.)
        Returns: (module, subpath, target_module_name, post_norm_mod_or_None)
        """
        candidates = []
        mlp = getattr(layer_mod, "mlp", None) or getattr(layer_mod, "feed_forward", None)
        if mlp is not None:
            post_ffn = getattr(layer_mod, "post_feedforward_layernorm", None)
            for attr in ("down_proj", "w2", "c_proj"):
                if hasattr(mlp, attr):
                    candidates.append((getattr(mlp, attr), f"mlp.{attr}", attr, post_ffn))
            for se_attr in ("shared_experts", "shared_expert"):
                se = getattr(mlp, se_attr, None)
                if se is not None:
                    for attr in ("down_proj", "w2", "c_proj"):
                        if hasattr(se, attr):
                            candidates.append((getattr(se, attr), f"mlp.{se_attr}.{attr}", attr, None))

        shared_mlp = getattr(layer_mod, "shared_mlp", None)
        if shared_mlp is not None:
            for attr in ("output_linear", "down_proj"):
                if hasattr(shared_mlp, attr):
                    candidates.append((getattr(shared_mlp, attr), f"shared_mlp.{attr}", attr, None))

        attn = getattr(layer_mod, "self_attn", None) or getattr(layer_mod, "attn", None)
        if attn is not None:
            # Only Gemma/Glimmer sandwich-norm models have a true post-attention norm before residual add
            # (Llama/Qwen/Mixtral/Granite/DeepSeek `post_attention_layernorm` is pre-MLP, not post-o_proj)
            post_attn = getattr(layer_mod, "post_attention_layernorm", None) if hasattr(layer_mod, "post_feedforward_layernorm") else None
            for attr in ("o_proj", "out_proj", "c_proj"):
                if hasattr(attn, attr):
                    candidates.append((getattr(attn, attr), f"self_attn.{attr}", attr, post_attn))

        # Prefer the first candidate that is actually LoRA-wrapped by vLLM
        for cand in candidates:
            if _is_lora_wrapped(cand[0]):
                return cand
        if candidates:
            return candidates[0]
        raise RuntimeError(f"Cannot locate dense LoRA-compatible projection on {type(layer_mod)}")

    def _detect_peft_prefix(self) -> str:
        m = self.model_runner.model
        mapper = getattr(type(m), "hf_to_vllm_mapper", None)
        pref_map = getattr(mapper, "orig_to_new_prefix", None) or {}
        if pref_map.get("model.language_model.") == "model.":
            return "base_model.model.model.language_model"
        return "base_model.model.model"

    def _active_model_name(self) -> str:
        mc = getattr(getattr(self, "vllm_config", None), "model_config", None)
        return str(getattr(mc, "model", "unknown"))

    def steering_model_info(self, payload: str = "{}") -> dict:
        self._steering_init_state()
        layers = self._get_decoder_layers()
        sample_layer = layers[self._default_target_layers()[0]]
        proj_mod, subpath, target_name, post_norm = self._get_target_proj(sample_layer)
        return {
            "model_name": self._active_model_name(),
            "num_layers": len(layers),
            "default_layers": self._default_target_layers(),
            "peft_prefix": self._detect_peft_prefix(),
            "target_subpath": subpath,
            "target_module": target_name,
            "target_lora_wrapped": _is_lora_wrapped(proj_mod),
            "has_post_norm": post_norm is not None,
            "tp_size": get_tensor_model_parallel_world_size(),
        }

    def _ensure_hooks_installed(self):
        dm = self._get_decoder_model()
        cls = type(dm)
        if not getattr(cls, "_steering_call_patched", False):
            orig_call = cls.__call__

            def _steering_call(mod, *args, **kwargs):
                if getattr(mod, "_steering_eager_bypass", False):
                    return torch.nn.Module.__call__(mod, *args, **kwargs)
                return orig_call(mod, *args, **kwargs)

            cls.__call__ = _steering_call
            cls._steering_call_patched = True

        runner = self.model_runner
        if not getattr(runner, "_steering_prep_patched", False):
            orig_prep = runner.prepare_inputs
            worker_ref = self

            def _wrapped_prepare_inputs(*args, **kwargs):
                input_batch = orig_prep(*args, **kwargs)
                tag = getattr(worker_ref, "_steer_tag", None)
                if tag:
                    slices = []
                    qsl = input_batch.query_start_loc_np
                    for i, rid in enumerate(input_batch.req_ids):
                        if tag in rid:
                            s = int(qsl[i])
                            e = int(qsl[i + 1])
                            if e - s >= 2:
                                slices.append((s, e))
                    worker_ref._steer_active_slices = slices
                    worker_ref._get_decoder_model()._steering_eager_bypass = bool(slices)
                else:
                    if getattr(worker_ref, "_steer_active_slices", None):
                        worker_ref._steer_active_slices = []
                    worker_ref._get_decoder_model()._steering_eager_bypass = False
                return input_batch

            runner.prepare_inputs = _wrapped_prepare_inputs
            runner._steering_prep_patched = True

    def steering_start_capture(self, payload: str = "{}") -> dict:
        """Attach temporary forward hooks isolated strictly to requests matching `capture_tag`."""
        self._steering_init_state()
        self.steering_stop_capture()
        cfg = json.loads(payload)
        bucket = cfg.get("bucket", "pos")
        raw_layers = cfg.get("layers")
        layers = [int(x) for x in raw_layers] if raw_layers else self._default_target_layers()
        capture_mlp = bool(cfg.get("capture_mlp", False))
        capture_tag = cfg.get("capture_tag", "steer-")

        self._steer_bucket = bucket
        self._steer_tag = capture_tag
        self._steer_active_slices = []
        self._steer_layers = layers
        self._steer_capture_mlp = capture_mlp
        self._steer_res[bucket] = {l: [] for l in layers}
        if capture_mlp:
            self._steer_mlp_x = {l: [] for l in layers}
            self._steer_mlp_y = {l: [] for l in layers}

        self._ensure_hooks_installed()
        dec_layers = self._get_decoder_layers()
        for l in layers:
            layer_mod = dec_layers[l]

            def _mk_res(li=l, b=bucket):
                def _hook(_mod, _inp, out):
                    slices = self._steer_active_slices
                    if not slices:
                        return
                    # vLLM fused-residual layers return (hidden_states, residual) where post-layer
                    # residual stream is hidden_states (Glimmer/Gemma) or hidden_states + residual (Llama/Qwen)
                    if isinstance(out, tuple) and len(out) >= 2 and isinstance(out[0], torch.Tensor) and isinstance(out[1], torch.Tensor):
                        h = out[0] if hasattr(_mod, "post_feedforward_layernorm") else (out[0] + out[1])
                    else:
                        h = out[0] if isinstance(out, tuple) else out
                    if h.ndim != 2:
                        return
                    for s, e in slices:
                        if e <= h.shape[0] and e > s:
                            self._steer_res[b][li].append(h[s:e][-3:].detach().float().mean(dim=0).cpu())
                return _hook

            self._steer_hooks.append(layer_mod.register_forward_hook(_mk_res()))

            if capture_mlp:
                proj_mod, _, _, _ = self._get_target_proj(layer_mod)

                def _mk_pre(li=l):
                    def _hook(_mod, inp):
                        slices = self._steer_active_slices
                        if not slices:
                            return
                        x = inp[0]
                        if x.ndim != 2:
                            return
                        for s, e in slices:
                            if e <= x.shape[0] and e > s:
                                self._steer_mlp_x[li].append(x[s:e][-12:].detach().to("cpu", dtype=torch.bfloat16))
                    return _hook

                def _mk_post(li=l):
                    def _hook(_mod, _inp, out):
                        slices = self._steer_active_slices
                        if not slices:
                            return
                        y = out[0] if isinstance(out, tuple) else out
                        if y.ndim != 2:
                            return
                        for s, e in slices:
                            if e <= y.shape[0] and e > s:
                                self._steer_mlp_y[li].append(y[s:e][-12:].detach().to("cpu", dtype=torch.bfloat16))
                    return _hook

                self._steer_hooks.append(proj_mod.register_forward_pre_hook(_mk_pre()))
                self._steer_hooks.append(proj_mod.register_forward_hook(_mk_post()))

        return {"status": "capturing", "bucket": bucket, "capture_tag": capture_tag, "layers": layers, "capture_mlp": capture_mlp}

    def steering_stop_capture(self, payload: str = "{}") -> dict:
        self._steering_init_state()
        self._steer_tag = None
        self._steer_active_slices = []
        self._get_decoder_model()._steering_eager_bypass = False
        for h in self._steer_hooks:
            h.remove()
        self._steer_hooks.clear()
        counts = {b: {l: len(v) for l, v in d.items()} for b, d in self._steer_res.items()}
        return {"status": "stopped", "counts": counts}

    def steering_commit_baseline(self, payload: str = "{}") -> dict:
        """Finalize cached neutral MLP activations (gathered across TP if TP>1), neg mean, and prot basis."""
        self._steering_init_state()
        self.steering_stop_capture()
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        dec_layers = self._get_decoder_layers()
        dev = self.device

        neg_mean = {}
        prot_vecs = {}
        neutral_cache = {}
        for l in self._steer_layers:
            neg_list = self._steer_res.get("neg", {}).get(l, [])
            if not neg_list:
                raise RuntimeError(f"No neutral residual activations captured for layer {l}")
            neg_mean[l] = torch.stack(neg_list, dim=0).mean(dim=0)
            prot_vecs[l] = list(self._steer_res.get("prot", {}).get(l, []))

            x_chunks = self._steer_mlp_x.get(l, [])
            y_chunks = self._steer_mlp_y.get(l, [])
            n = min(len(x_chunks), len(y_chunks))
            if n == 0:
                raise RuntimeError(f"No neutral MLP activations captured for layer {l}")
            X_local = torch.cat(x_chunks[:n], dim=0).to(dev)
            X_full = tensor_model_parallel_all_gather(X_local, dim=-1) if tp_size > 1 else X_local
            if tp_rank == 0:
                Y_raw = torch.cat(y_chunks[:n], dim=0)
                _, _, _, norm_mod = self._get_target_proj(dec_layers[l])
                if norm_mod is not None and hasattr(norm_mod, "weight"):
                    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
                    nw = norm_mod.weight.detach().to("cpu")
                    gemma_offset = ("gemma" in type(norm_mod).__name__.lower()) or (float(nw.float().mean().item()) < 0.5)
                    neutral_cache[l] = (X_full.to("cpu"), Y_raw, nw, eps, gemma_offset)
                else:
                    neutral_cache[l] = (X_full.to("cpu"), Y_raw, None, 1e-6, False)

        if tp_rank == 0:
            self._steer_neg_mean = neg_mean
            self._steer_prot_vecs = prot_vecs
            self._steer_neutral_cache = neutral_cache
            n_toks = next(iter(neutral_cache.values()))[0].shape[0]
            return {"status": "baseline_ready", "rank": 0, "layers": self._steer_layers, "n_tokens": int(n_toks)}
        return {"status": "baseline_ready", "rank": tp_rank}

    def steering_has_baseline(self, payload: str = "{}") -> dict:
        self._steering_init_state()
        tp_rank = get_tensor_model_parallel_rank()
        ready = (self._steer_neutral_cache is not None) if tp_rank == 0 else True
        return {"ready": ready, "rank": tp_rank, "layers": self._steer_layers, "model_name": self._active_model_name()}

    def steering_fit_and_save(self, payload: str = "{}") -> dict:
        """Compute/update steering vectors and distill 4-layer r=8 PEFT LoRA on rank 0 (~0.5s!)."""
        self._steering_init_state()
        self.steering_stop_capture()
        tp_rank = get_tensor_model_parallel_rank()
        if tp_rank != 0:
            return {"status": "skipped_non_rank0", "rank": tp_rank}

        if self._steer_neutral_cache is None or self._steer_neg_mean is None:
            raise RuntimeError("Baseline not initialized — call steering_commit_baseline first")

        t0 = time.time()
        cfg = json.loads(payload)
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_layers = cfg.get("layers")
        layers = [int(x) for x in raw_layers] if raw_layers else list(self._steer_layers)
        alpha = float(cfg.get("alpha", 4.5))
        alpha_scale = float(cfg.get("alpha_scale", 1.0))
        delta_weight = float(cfg.get("delta_weight", 0.0))
        use_pos_bucket = bool(cfg.get("use_pos_bucket", True))
        existing_vectors_path = cfg.get("existing_vectors_path")
        lora_r = int(cfg.get("lora_r", 8))
        lora_alpha = float(cfg.get("lora_alpha", 16.0))
        steps = int(cfg.get("steps", 100))
        lr = float(cfg.get("lr", 2.5e-3))
        base_model_name = cfg.get("base_model_name") or self._active_model_name()

        cur_vecs = None
        if existing_vectors_path and Path(existing_vectors_path).exists():
            cur_vecs = torch.load(existing_vectors_path, map_location="cpu", weights_only=True)

        new_vecs = {}
        stats = {}
        per_layer_alpha = alpha / len(layers)
        for l in layers:
            v_base = cur_vecs[l].float() * alpha_scale if (cur_vecs is not None and l in cur_vecs) else None
            v_delta = None
            rem_frac = 0.0
            if use_pos_bucket:
                pos_list = self._steer_res.get("pos", {}).get(l, [])
                if not pos_list:
                    raise RuntimeError(f"No positive activations captured for layer {l}")
                pos_mean = torch.stack(pos_list, dim=0).mean(dim=0)
                raw_v = (pos_mean - self._steer_neg_mean[l]).float()
                v_clean, rem_frac = _gram_schmidt_clean(raw_v, self._steer_prot_vecs.get(l, []))
                v_delta = v_clean

            if v_base is None:
                if v_delta is None:
                    raise RuntimeError("Neither existing vectors nor positive activations provided")
                new_vecs[l] = v_delta * per_layer_alpha
            else:
                if v_delta is not None and abs(delta_weight) > 1e-8:
                    new_vecs[l] = v_base + v_delta * (delta_weight / len(layers))
                else:
                    new_vecs[l] = v_base
            stats[str(l)] = {"vec_norm": round(float(new_vecs[l].norm().item()), 2), "gs_removed_pct": round(rem_frac * 100, 1)}

        dev = self.device
        dec_layers = self._get_decoder_layers()
        peft_prefix = self._detect_peft_prefix()
        _, subpath, target_name, _ = self._get_target_proj(dec_layers[layers[0]])
        sd = {}
        scale = lora_alpha / lora_r

        with torch.enable_grad():
            for l in layers:
                X_cpu, Y_raw_cpu, nw_cpu, eps, gemma_offset = self._steer_neutral_cache[l]
                X = X_cpu.to(dev, dtype=torch.float32)
                Y_raw = Y_raw_cpu.to(dev, dtype=torch.float32)
                nw = nw_cpu.to(dev, dtype=torch.float32) if nw_cpu is not None else None
                v_l = new_vecs[l].to(dev, dtype=torch.float32)

                with torch.no_grad():
                    Y_base = _apply_post_ffn_norm(Y_raw, nw, eps, gemma_offset)
                    # Only norm-preserve when passing through a post-FFN RMSNorm (Glimmer/Gemma);
                    # for direct residual-add projections (Llama/Qwen/MoE o_proj & shared_experts),
                    # add v_l directly so small sub-block outputs don't clamp away the steering vector!
                    Y_tgt = _norm_preserving_add(Y_base, v_l.unsqueeze(0)) if nw is not None else (Y_base + v_l.unsqueeze(0))

                in_f, out_f = X.shape[1], Y_raw.shape[1]
                lora_A = torch.empty((lora_r, in_f), device=dev, dtype=torch.float32)
                torch.nn.init.kaiming_uniform_(lora_A, a=math.sqrt(5))
                lora_B = torch.zeros((out_f, lora_r), device=dev, dtype=torch.float32)
                lora_A.requires_grad_(True)
                lora_B.requires_grad_(True)

                opt = torch.optim.AdamW([lora_A, lora_B], lr=lr, weight_decay=0.0)
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    delta = F.linear(F.linear(X, lora_A), lora_B) * scale
                    out = _apply_post_ffn_norm(Y_raw + delta, nw, eps, gemma_offset)
                    loss = F.mse_loss(out, Y_tgt)
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    delta = F.linear(F.linear(X, lora_A), lora_B) * scale
                    out = _apply_post_ffn_norm(Y_raw + delta, nw, eps, gemma_offset)
                    d_mean = (out - Y_base).mean(dim=0, keepdim=True)
                    cos = float(F.cosine_similarity(d_mean, v_l.unsqueeze(0)).item())
                    stats[str(l)]["mse"] = round(float(loss.item()), 5)
                    stats[str(l)]["cos"] = round(cos, 4)

                kp = f"{peft_prefix}.layers.{l}.{subpath}"
                sd[f"{kp}.lora_A.weight"] = lora_A.detach().to("cpu", dtype=torch.bfloat16).contiguous()
                sd[f"{kp}.lora_B.weight"] = lora_B.detach().to("cpu", dtype=torch.bfloat16).contiguous()

        tmp_st = out_dir / "adapter_model.safetensors.tmp"
        save_file(sd, str(tmp_st))
        tmp_st.chmod(0o644)
        tmp_st.replace(out_dir / "adapter_model.safetensors")

        torch.save(new_vecs, out_dir / "vectors.pt")
        (out_dir / "adapter_config.json").write_text(json.dumps({
            "alpha_pattern": {},
            "auto_mapping": None,
            "base_model_name_or_path": base_model_name,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "init_lora_weights": True,
            "layers_pattern": None,
            "layers_to_transform": layers,
            "lora_alpha": int(lora_alpha),
            "lora_dropout": 0.0,
            "modules_to_save": None,
            "peft_type": "LORA",
            "r": int(lora_r),
            "rank_pattern": {},
            "revision": None,
            "target_modules": [target_name],
            "task_type": "CAUSAL_LM",
        }, indent=2) + "\n")

        return {"status": "ok", "model_name": base_model_name, "target_subpath": subpath, "elapsed_s": round(time.time() - t0, 2), "stats": stats}
