# vllm-lora-steerer

**General-purpose inline activation-steering LoRA plugin for vLLM.**

Pass a `steering` instruction directly on any `/v1/chat/completions` or `/v1/completions` request — `vllm-lora-steerer` compiles a rank-8 PEFT LoRA directly inside your running vLLM workers in **~3–4 seconds**, caches it on disk by content hash, and transparently LRU-loads it for every matching request with zero extra endpoints, zero UUID management, and zero overhead on normal traffic.

Works across **Dense**, **Shared-Expert MoE**, and **Routed-Only MoE** architectures (`TP=1` and `TP>1`).

---

## Usage

### 1. Start vLLM with the plugin

```bash
pip install git+https://github.com/meepen/vllm-lora-steerer.git

VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
LORA_ROOT=/models/steering-loras \
vllm serve /models/your-model \
  --served-model-name my-model \
  --port 8000 \
  --enable-lora --max-loras 4 --max-lora-rank 8 \
  --worker-extension-cls vllm_steering_ext.SteeringWorkerExtension \
  --middleware vllm_steering_middleware.SteeringMiddleware
```

*(See [`docker-compose.example.yml`](docker-compose.example.yml) for Docker Compose.)*

### 2. Pass `steering` inline on `/v1/chat/completions`

#### Simple string (`curl`)
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-model",
    "steering": "You are terse, dryly witty, and allergic to filler.",
    "steering_alpha": 3.5,
    "messages": [
      {"role": "user", "content": "Explain why HTTP/3 uses QUIC."}
    ]
  }'
```

#### Structured object (with optional custom baseline & negative steering)
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
resp = client.chat.completions.create(
    model="my-model",
    messages=[{"role": "user", "content": "Review this pull request."}],
    extra_body={
        "steering": {
            "concept": "You are a blunt, incisive principal engineer who gives direct, high-signal feedback.",
            "baseline": "You are a helpful assistant.",
            "alpha": 3.5,
            "negative": "excessive praise and polite corporate hedging",
            "negative_weight": 2.0,
        }
    },
)
```

---

## Request Parameters

All steering parameters are stripped from the JSON body before forwarding to vLLM:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `steering` | `string \| object` | — | Positive steering system prompt, or `{concept, baseline, alpha, negative, negative_weight}` |
| `steering_alpha` | `float` | `3.5` | Total steering strength across target layers (`2.5` subtle · `3.5` balanced · `5.0+` strong) |
| `steering_baseline` | `string` | `"You are a helpful assistant."` | Neutral baseline system prompt subtracted from `steering` (`pos - baseline`) |
| `steering_negative` | `string` | `""` | Optional negative steering system prompt to steer *away* from |
| `steering_negative_weight` | `float` | `2.0` | Subtraction strength when `steering_negative` is set |

### Response Headers
- `GET /v1/models` annotates each model entry with `supported_parameters` (`steering`, `steering_alpha`, `steering_baseline`, `steering_negative`, `steering_negative_weight`) and `capabilities: {"steering": true}` so clients can auto-detect plugin support from the standard OpenAI `/v1/models` JSON.
- Steered `/v1/chat/completions` & `/v1/completions` responses include:
  - `X-Steering-Lora: s-<hash>` — deterministic cache ID of the applied LoRA
  - `X-Steering-Cache: hit | miss` — whether the LoRA was served from disk/GPU cache or compiled inline

---

## How It Works

```
OpenAI Client (/v1/chat/completions with inline `steering` JSON param)
        │
        ▼
vLLM OpenAI Server (:8000)
  ├── SteeringMiddleware (vllm_steering_middleware.py)
  │     ├── Advertises steering in /v1/models JSON (supported_parameters + capabilities)
  │     ├── Strips steering params before vLLM validates the request
  │     ├── Hashes (base_model, baseline, alpha, concept, negative) -> s-<sha256[:12]>
  │     ├── Cache hit: LRU-loads into vLLM (~0ms hot / ~80ms from disk)
  │     └── Cache miss: compiles inline (~3-4s), saves to LORA_ROOT, LRU-loads
  └── SteeringWorkerExtension (vllm_steering_ext.SteeringWorkerExtension)
        ├── X-Request-Id + query_start_loc_np slice isolation (concurrent-safe)
        ├── Temporary eager bypass ONLY on tagged capture steps (0% overhead on normal traffic)
        ├── Gram-Schmidt orthogonalization against protected capabilities (code/math/science)
        └── ~0.5s GPU rank-8 PEFT distillation (TP=1 and TP>1 all-gather)
```

### Supported Architectures

| Architecture Family | Target Projection | Post-Norm Handling |
|---|---|---|
| **Dense Transformers** (Gemma 2/3, Glimmer, Llama, Qwen, Mistral) | `mlp.down_proj` (`w2` / `c_proj`) | Auto-detects Gemma/Glimmer `post_feedforward_layernorm` vs direct residual add |
| **Shared-Expert MoEs** (DeepSeek-V2/V3, GLM-4.5-MoE, GraniteMoeShared) | `mlp.shared_experts.down_proj` / `shared_mlp.output_linear` | Direct residual add |
| **Routed-Only MoEs** (Mixtral, Qwen3-MoE, GraniteMoe, PhiMoE) | `self_attn.o_proj` | Direct residual add |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LORA_ROOT` | `/models/steering-loras` | Cache directory for compiled LoRAs |
| `MAX_LORAS` | `4` | Must match vLLM's `--max-loras` (controls LRU eviction) |
| `BASE_MODEL` | *(auto-detected)* | Optional override for the served base model name |
| `STEERING_DEFAULT_ALPHA` | `3.5` | Default steering strength when `steering_alpha` is omitted |
| `STEERING_DEFAULT_BASELINE` | `"You are a helpful assistant."` | Default neutral baseline system prompt |

## License

MIT — see [`LICENSE`](LICENSE).
