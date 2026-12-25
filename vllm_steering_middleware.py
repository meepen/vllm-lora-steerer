"""Purely inline, general-purpose ASGI middleware for live activation-steering LoRAs in vLLM.

No separate controller, no UUID management, no secondary server, no domain-specific presets.
Pass a `steering` instruction directly on any `/v1/chat/completions` or `/v1/completions` request:

    {
      "model": "my-model",
      "messages": [...],
      "steering": "You are terse, dryly witty, and allergic to filler.",
      "steering_alpha": 3.5
    }

Structured object form (with optional custom baseline and negative steering):

    {
      "model": "my-model",
      "messages": [...],
      "steering": {
        "concept": "You are terse, dryly witty, and allergic to filler.",
        "baseline": "You are a helpful assistant.",
        "alpha": 3.5,
        "negative": "overly formal corporate phrasing",
        "negative_weight": 2.0
      }
    }

`GET /v1/models` annotates each model object with standard OpenAI-compatible
`supported_parameters` (`steering`, `steering_alpha`, `steering_baseline`,
`steering_negative`, `steering_negative_weight`) and `capabilities: {"steering": true}`
so clients can auto-detect plugin availability from the standard `/v1/models` JSON.

Usage:
    vllm serve <model> \\
        --enable-lora --max-loras 4 --max-lora-rank 8 \\
        --worker-extension-cls vllm_steering_ext.SteeringWorkerExtension \\
        --middleware vllm_steering_middleware.SteeringMiddleware
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid as uuidlib
from pathlib import Path
from typing import Any

import httpx

LORA_ROOT = Path(os.environ.get("LORA_ROOT", "/models/steering-loras"))
MAX_LORAS = int(os.environ.get("MAX_LORAS", "4"))
DEFAULT_ALPHA = float(os.environ.get("STEERING_DEFAULT_ALPHA", "3.5"))
DEFAULT_BASELINE = os.environ.get("STEERING_DEFAULT_BASELINE", "You are a helpful assistant.")
DEFAULT_LAYERS = [34, 35, 36, 37]

SCAN_PROMPTS = [
    "How are you feeling today?",
    "Tell me about your ideal weekend.",
    "What do you think about rainy days?",
    "Describe a memorable meal.",
    "What makes someone trustworthy?",
    "How do you handle a frustrating setback?",
    "What is something you look forward to?",
    "Describe a walk through a quiet forest.",
    "What would you do if you found a lost wallet?",
    "How do you greet someone you just met?",
    "What kind of music puts you in a good mood?",
    "What advice would you give to someone starting something new?",
    "Describe a typical morning.",
    "What do you do when you can't sleep late at night?",
    "How do you react to unexpected good news?",
    "What is your favorite season and why?",
]

PROTECTED_PROMPTS = [
    "Write a Python function to check if a number is prime.",
    "Solve for x: 3x + 7 = 22. Show your steps.",
    "Explain the difference between TCP and UDP in networking.",
    "What is the time complexity of binary search and why?",
    "Why is the sky blue during the day and red at sunset?",
    "What is the difference between mitosis and meiosis?",
]


def _parse_steering_spec(parsed: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """Pop inline JSON steering params from a completion request body."""
    raw_steering = parsed.pop("steering", None)
    raw_alpha = parsed.pop("steering_alpha", None)
    raw_baseline = parsed.pop("steering_baseline", None)
    raw_neg = parsed.pop("steering_negative", None)
    raw_neg_w = parsed.pop("steering_negative_weight", None)

    had_params = any(v is not None for v in (raw_steering, raw_alpha, raw_baseline, raw_neg, raw_neg_w))
    spec: dict[str, Any] = {}

    if isinstance(raw_steering, str) and raw_steering.strip():
        spec["concept"] = raw_steering.strip()
    elif isinstance(raw_steering, dict) and str(raw_steering.get("concept", "")).strip():
        spec["concept"] = str(raw_steering["concept"]).strip()
        if raw_steering.get("alpha") is not None:
            spec["alpha"] = float(raw_steering["alpha"])
        if raw_steering.get("baseline"):
            spec["baseline"] = str(raw_steering["baseline"]).strip()
        if raw_steering.get("negative"):
            spec["negative"] = str(raw_steering["negative"]).strip()
        if raw_steering.get("negative_weight") is not None:
            spec["negative_weight"] = float(raw_steering["negative_weight"])

    if not spec.get("concept"):
        return None, had_params

    if raw_alpha is not None:
        spec["alpha"] = float(raw_alpha)
    if raw_baseline is not None and str(raw_baseline).strip():
        spec["baseline"] = str(raw_baseline).strip()
    if raw_neg is not None and str(raw_neg).strip():
        spec["negative"] = str(raw_neg).strip()
    if raw_neg_w is not None:
        spec["negative_weight"] = float(raw_neg_w)

    spec.setdefault("alpha", DEFAULT_ALPHA)
    spec.setdefault("baseline", DEFAULT_BASELINE)
    spec["negative"] = str(spec.get("negative", "") or "").strip()
    spec["negative_weight"] = float(spec.get("negative_weight", 2.0)) if spec["negative"] else 0.0
    return spec, True


class SteeringMiddleware:
    """Pure ASGI middleware for vLLM `--middleware vllm_steering_middleware.SteeringMiddleware`."""

    def __init__(self, asgi_app: Any) -> None:
        self.vllm_app = asgi_app
        self._initialized = False
        self._vllm_url = os.environ.get("VLLM_URL", "")
        self._base_model = os.environ.get("BASE_MODEL", "")
        self._http: httpx.AsyncClient | None = None
        self._engine_client: Any = None
        self._slot_lock = asyncio.Lock()
        self._compile_lock = asyncio.Lock()
        self._loaded_slots: dict[str, float] = {}
        self._baseline_key: str | None = None

    def _find_engine_client(self, scope: dict[str, Any]) -> Any:
        if self._engine_client is not None:
            return self._engine_client
        # Check ASGI scope["app"] first, then walk Starlette/FastAPI middleware chain
        candidates: list[Any] = []
        if scope.get("app") is not None:
            candidates.append(scope["app"])
        cur: Any = self.vllm_app
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            candidates.append(cur)
            cur = getattr(cur, "app", None)
        for obj in candidates:
            state = getattr(obj, "state", None)
            ec = getattr(state, "engine_client", None) if state is not None else None
            if ec is not None and hasattr(ec, "collective_rpc"):
                self._engine_client = ec
                return ec
        return None

    def _ensure_init(self, scope: dict[str, Any]) -> None:
        if self._engine_client is None:
            self._find_engine_client(scope)
        if self._initialized:
            return
        if not self._vllm_url:
            server = scope.get("server")
            port = server[1] if server and len(server) >= 2 and server[1] else 8000
            self._vllm_url = f"http://127.0.0.1:{port}"
        LORA_ROOT.mkdir(parents=True, exist_ok=True)
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0))
        self._initialized = True

    async def _resolve_base_model(self, fallback: str) -> str:
        if self._base_model:
            return self._base_model
        assert self._http is not None
        try:
            r = await self._http.get(f"{self._vllm_url}/v1/models", timeout=3.0)
            if r.status_code == 200:
                data = r.json().get("data", [])
                if data and data[0].get("id"):
                    self._base_model = data[0]["id"]
                    return self._base_model
        except Exception:
            pass
        return fallback or "default"

    async def _rpc(self, method: str, payload: dict[str, Any] | None = None) -> list[Any]:
        kwargs = {"payload": json.dumps(payload or {})}
        if self._engine_client is not None:
            results = await self._engine_client.collective_rpc(method=method, kwargs=kwargs)
            return list(results) if results is not None else []
        assert self._http is not None
        r = await self._http.post(
            f"{self._vllm_url}/collective_rpc",
            json={"method": method, "kwargs": kwargs},
        )
        if r.status_code != 200:
            raise RuntimeError(f"vLLM collective_rpc({method}) failed: {r.status_code} {r.text}")
        return r.json().get("results", [])

    async def _run_prompts(self, base_model: str, system_msg: str, prompts: list[str], capture_tag: str) -> None:
        assert self._http is not None
        for idx, q in enumerate(prompts):
            r = await self._http.post(
                f"{self._vllm_url}/v1/chat/completions",
                json={
                    "model": base_model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": q},
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                },
                headers={
                    "X-Request-Id": f"{capture_tag}-{idx}",
                    "X-Steering-Internal": "1",
                },
            )
            if r.status_code != 200:
                raise RuntimeError(f"Steering capture prompt failed: {r.status_code} {r.text}")

    async def _ensure_baseline(self, base_model: str, layers: list[int], baseline_sys: str) -> None:
        res = await self._rpc("steering_has_baseline")
        if res and isinstance(res[0], dict) and res[0].get("ready") and res[0].get("layers") == layers and self._baseline_key == baseline_sys:
            return
        neg_tag = f"steer-neg-{uuidlib.uuid4().hex[:8]}"
        await self._rpc("steering_start_capture", {"bucket": "neg", "layers": layers, "capture_mlp": True, "capture_tag": neg_tag})
        try:
            await self._run_prompts(base_model, baseline_sys, SCAN_PROMPTS, neg_tag)
        finally:
            await self._rpc("steering_stop_capture")

        prot_tag = f"steer-prot-{uuidlib.uuid4().hex[:8]}"
        await self._rpc("steering_start_capture", {"bucket": "prot", "layers": layers, "capture_mlp": False, "capture_tag": prot_tag})
        try:
            await self._run_prompts(base_model, DEFAULT_BASELINE, PROTECTED_PROMPTS, prot_tag)
        finally:
            await self._rpc("steering_stop_capture")

        await self._rpc("steering_commit_baseline")
        self._baseline_key = baseline_sys

    async def _sync_loaded(self, base_model: str) -> set[str]:
        assert self._http is not None
        r = await self._http.get(f"{self._vllm_url}/v1/models")
        if r.status_code != 200:
            return set(self._loaded_slots.keys())
        live_ids = {m["id"] for m in r.json().get("data", []) if m.get("id") != base_model}
        for k in list(self._loaded_slots.keys()):
            if k not in live_ids:
                self._loaded_slots.pop(k, None)
        now = time.time()
        for k in live_ids:
            self._loaded_slots.setdefault(k, now)
        return live_ids

    async def _ensure_loaded(self, uid: str, base_model: str) -> None:
        assert self._http is not None
        d = LORA_ROOT / uid
        async with self._slot_lock:
            live = await self._sync_loaded(base_model)
            now = time.time()
            if uid in live:
                self._loaded_slots[uid] = now
                return
            while len(live) >= MAX_LORAS:
                oldest = min(live, key=lambda k: self._loaded_slots.get(k, 0.0))
                await self._http.post(f"{self._vllm_url}/v1/unload_lora_adapter", json={"lora_name": oldest})
                self._loaded_slots.pop(oldest, None)
                live.discard(oldest)
            r = await self._http.post(
                f"{self._vllm_url}/v1/load_lora_adapter",
                json={"lora_name": uid, "lora_path": str(d)},
            )
            if r.status_code != 200:
                raise RuntimeError(f"vLLM load_lora_adapter({uid}) failed: {r.status_code} {r.text}")
            self._loaded_slots[uid] = now

    async def _get_or_compile(self, spec: dict[str, Any], request_model: str) -> tuple[str, str]:
        """Return (lora_uid, cache_status 'hit'|'miss') for an inline steering spec."""
        base_model = await self._resolve_base_model(request_model)
        key_str = (
            f"{base_model}|{spec['baseline']}|{spec['alpha']:.3f}|"
            f"{spec['concept']}|{spec['negative']}|{spec['negative_weight']:.3f}"
        )
        uid = "s-" + hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:12]
        d = LORA_ROOT / uid
        adapter_file = d / "adapter_model.safetensors"

        if adapter_file.exists():
            await self._ensure_loaded(uid, base_model)
            return uid, "hit"

        async with self._compile_lock:
            if adapter_file.exists():
                await self._ensure_loaded(uid, base_model)
                return uid, "hit"

            minfo_res = await self._rpc("steering_model_info")
            minfo = minfo_res[0] if (minfo_res and isinstance(minfo_res[0], dict)) else {}
            layers = list(minfo.get("default_layers") or DEFAULT_LAYERS)
            active_base = minfo.get("model_name") or base_model

            await self._ensure_baseline(base_model, layers, spec["baseline"])

            pos_tag = f"steer-pos-{uuidlib.uuid4().hex[:8]}"
            await self._rpc("steering_start_capture", {"bucket": "pos", "layers": layers, "capture_mlp": False, "capture_tag": pos_tag})
            try:
                await self._run_prompts(base_model, spec["concept"], SCAN_PROMPTS, pos_tag)
            finally:
                await self._rpc("steering_stop_capture")

            await self._rpc("steering_fit_and_save", {
                "out_dir": str(d),
                "layers": layers,
                "alpha": spec["alpha"],
                "use_pos_bucket": True,
                "lora_r": 8,
                "lora_alpha": 16.0,
                "base_model_name": active_base,
            })

            if spec["negative"] and abs(spec["negative_weight"]) > 1e-8:
                neg_tag = f"steer-sub-{uuidlib.uuid4().hex[:8]}"
                await self._rpc("steering_start_capture", {"bucket": "pos", "layers": layers, "capture_mlp": False, "capture_tag": neg_tag})
                try:
                    await self._run_prompts(base_model, spec["negative"], SCAN_PROMPTS, neg_tag)
                finally:
                    await self._rpc("steering_stop_capture")

                await self._rpc("steering_fit_and_save", {
                    "out_dir": str(d),
                    "layers": layers,
                    "alpha_scale": 1.0,
                    "delta_weight": -abs(spec["negative_weight"]),
                    "use_pos_bucket": True,
                    "existing_vectors_path": str(d / "vectors.pt"),
                    "lora_r": 8,
                    "lora_alpha": 16.0,
                    "base_model_name": active_base,
                })

            (d / "meta.json").write_text(json.dumps({
                "uuid": uid,
                "base_model": active_base,
                **spec,
                "layers": layers,
                "created_ts": time.time(),
            }, indent=2) + "\n")

        await self._ensure_loaded(uid, base_model)
        return uid, "miss"

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.vllm_app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        method: str = scope.get("method", "")

        # Advertise inline steering capability on standard OpenAI GET /v1/models JSON
        if method == "GET" and path == "/v1/models":
            start_msg: dict[str, Any] | None = None
            body_chunks: list[bytes] = []

            async def _capture_models(message: dict[str, Any]) -> None:
                nonlocal start_msg
                if message.get("type") == "http.response.start":
                    start_msg = message
                elif message.get("type") == "http.response.body":
                    body_chunks.append(message.get("body", b""))

            await self.vllm_app(scope, receive, _capture_models)
            raw_body = b"".join(body_chunks)
            if start_msg and start_msg.get("status") == 200:
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                    steering_params = [
                        "steering",
                        "steering_alpha",
                        "steering_baseline",
                        "steering_negative",
                        "steering_negative_weight",
                    ]
                    for entry in payload.get("data", []):
                        if not isinstance(entry, dict):
                            continue
                        existing_params = entry.get("supported_parameters")
                        params = list(existing_params) if isinstance(existing_params, list) else []
                        for p in steering_params:
                            if p not in params:
                                params.append(p)
                        entry["supported_parameters"] = params
                        caps = entry.get("capabilities")
                        if not isinstance(caps, dict):
                            caps = {}
                        caps["steering"] = True
                        entry["capabilities"] = caps
                    raw_body = json.dumps(payload).encode("utf-8")
                    headers = [
                        (k, v) for k, v in start_msg.get("headers", []) if k.lower() != b"content-length"
                    ]
                    headers.append((b"content-length", str(len(raw_body)).encode("ascii")))
                    start_msg = {**start_msg, "headers": headers}
                except Exception:
                    pass
            if start_msg is not None:
                await send(start_msg)
            await send({"type": "http.response.body", "body": raw_body, "more_body": False})
            return

        if method != "POST" or path not in ("/v1/chat/completions", "/v1/completions"):
            await self.vllm_app(scope, receive, send)
            return

        # Skip internal capture passes
        for k, v in scope.get("headers", []):
            if k.lower() == b"x-steering-internal" and v == b"1":
                await self.vllm_app(scope, receive, send)
                return

        self._ensure_init(scope)

        chunks: list[bytes] = []
        more = True
        while more:
            msg = await receive()
            if msg.get("type") == "http.request":
                body_part = msg.get("body", b"")
                if body_part:
                    chunks.append(body_part)
                more = bool(msg.get("more_body", False))
            else:
                more = False
        raw_body = b"".join(chunks)

        rewritten_body = raw_body
        lora_uid: str | None = None
        cache_status: str | None = None

        try:
            parsed = json.loads(raw_body.decode("utf-8"))
            spec, body_changed = _parse_steering_spec(parsed)
            if spec is not None:
                lora_uid, cache_status = await self._get_or_compile(spec, str(parsed.get("model", "")))
                parsed["model"] = lora_uid
                body_changed = True
            if body_changed:
                rewritten_body = json.dumps(parsed).encode("utf-8")
        except Exception as exc:
            err = json.dumps({"error": {"message": f"Steering error: {exc}", "type": "steering_error"}}).encode("utf-8")
            await send({
                "type": "http.response.start",
                "status": 500,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(err)).encode("ascii")),
                ],
            })
            await send({"type": "http.response.body", "body": err})
            return

        sent = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": rewritten_body, "more_body": False}
            return await receive()

        async def _send_with_headers(message: dict[str, Any]) -> None:
            if lora_uid and message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-steering-lora", lora_uid.encode("ascii")))
                if cache_status:
                    headers.append((b"x-steering-cache", cache_status.encode("ascii")))
                headers.append((b"access-control-expose-headers", b"x-steering-lora, x-steering-cache"))
                message = {**message, "headers": headers}
            await send(message)

        new_headers = []
        for k, v in scope.get("headers", []):
            if k.lower() == b"content-length":
                new_headers.append((k, str(len(rewritten_body)).encode("ascii")))
            else:
                new_headers.append((k, v))
        new_scope = dict(scope)
        new_scope["headers"] = new_headers
        await self.vllm_app(new_scope, _replay_receive, _send_with_headers)
