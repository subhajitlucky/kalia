# Serving KALIA

KALIA is a **base language model**, not an assistant. This directory contains a
small serving harness that puts a door on it:

- a browser **playground** for raw text continuation;
- an **OpenAI-compatible API** so tools such as Open WebUI can connect;
- no change to any checkpoint, config, or training code.

The harness is deliberately separate from the model. If the server is deleted,
KALIA is unchanged.

## What it is, plainly

| piece | what it does |
|---|---|
| `serve_kalia.py` | loads a checkpoint, exposes `/v1`, streams tokens |
| `web/playground.html` | the page at `/` — type a beginning, read the continuation |
| `/v1/chat/completions` | continues the last message; with `--adapter`, wraps in `User:` / `Assistant:` |
| `/v1/completions` | raw continuation, no chat wrapper |
| Open WebUI | a polished chat UI that speaks OpenAI; it does not make the model smarter |

The chat endpoint is a **format adapter**, not an instruction-tuning step. For
the base checkpoints it sends the last message as a plain continuation. With
`--adapter` it uses the X56 `User:` / `Assistant:` format. A 58M/150M base
model will often ignore the instruction and continue the text. That is
expected. The honest demo is **Continue text**.

## Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-serve.txt
```

`torch` and `tiktoken` are the only model dependencies. FastAPI and uvicorn are
only for the HTTP layer.

## Run

Public 58M only — the fastest first run:

```bash
python serve_kalia.py --models kalia-v031
```

Both models:

```bash
export HF_TOKEN=...          # read access to the private kalia-v150-run repo
python serve_kalia.py --models kalia-v031,kalia-v150
```

The 150M checkpoint is private. Without a token the server still starts with
the 58M and reports the 150M load error at `/health`. It does not silently
pretend the model is there.

Useful flags:

```bash
python serve_kalia.py \
  --models kalia-v031 \
  --device cpu \
  --dtype float32 \
  --host 127.0.0.1 \
  --port 8000
```

- `--device auto` picks CUDA when available, otherwise CPU.
- `--dtype float32` is the safe default. `float16` on CPU is usually slower.
- `--kv-cache` is on by default. It preallocates K/V per layer and avoids
  re-running the prefix; `--no-kv-cache` restores the old path. The design and
  the real-checkpoint gate are in [kv-cache.md](kv-cache.md). Measured on
  Kaggle CPU: 14.96× (150M) and 16.91× (58M) at 128 prompt + 256 new tokens,
  with identical greedy tokens.
- `--api-key` (or `KALIA_API_KEY`) requires `Authorization: Bearer ...`.
- `--v031-ckpt` / `--v150-ckpt` point at local files instead of downloading.
- `--adapter` attaches the X56 LoRA to the v0.3.1 base for the research-preview
  chat behaviour. It is a null result; do not expect a general assistant.

Open <http://127.0.0.1:8000/> for the playground.

## API

### List models

```bash
curl http://127.0.0.1:8000/v1/models
```

### Raw completion

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kalia-v031",
    "prompt": "Once upon a time",
    "max_tokens": 64,
    "temperature": 0.8,
    "top_k": 200
  }'
```

### Chat-shaped completion

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kalia-v031",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 32,
    "temperature": 0.7
  }'
```

### Streaming

Add `"stream": true`. The server emits OpenAI-style `data:` chunks and ends
with `data: [DONE]`.

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kalia-v031",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

### Playground endpoint

`POST /api/generate` is a simpler SSE stream used by the page:

```json
{
  "model": "kalia-v031",
  "mode": "continue",
  "prompt": "Once upon a time",
  "max_new_tokens": 160,
  "temperature": 0.8,
  "top_k": 200,
  "stream": true
}
```

`mode: "chat"` sends the prompt through the model's chat template: plain
continuation for the base checkpoints, X56 `User:` / `Assistant:` when an
adapter is loaded.

## What is supported

| OpenAI field | behaviour |
|---|---|
| `model` | required when more than one model is loaded |
| `prompt` / `messages` | text only; multimodal parts are reduced to their text |
| `max_tokens`, `max_completion_tokens` | accepted; capped by `--max-new-tokens` |
| `temperature` | `0` = greedy |
| `top_p`, `top_k` | supported |
| `stop` | string or list; chat also stops at the next `User:` |
| `seed` | local torch generator; reproducible on the same device/dtype |
| `stream` | SSE streaming |
| `stream_options.include_usage` | final usage chunk |
| `n` | only `1` |
| `frequency_penalty`, `presence_penalty` | applied to generated tokens |
| `logprobs`, `logit_bias`, tools | ignored / unsupported |

## What it will feel like

- **58M raw:** a small storyteller. It continues a sentence; it does not answer
  questions reliably.
- **58M + X56 adapter:** greetings, refusals, some arithmetic, two-turn
  copying. Context QA was 0.000; held-out instructions 0.35. Research preview.
- **150M raw:** a better text model than the 58M, with a 9-task mean of 0.4435.
  It is still a base model, and it has no chat adapter.
- **KV cache:** the incremental cache is on by default and avoids re-running
  the prefix. The real checkpoints matched the old path exactly, and the
  measured speedup was 14.96× (150M) / 16.91× (58M) at 128 prompt + 256 new
  tokens. `--no-kv-cache` restores full recompute; see
  [kv-cache.md](kv-cache.md). This is still a demo server, not a production
  engine.

## Open WebUI

See [open-webui.md](open-webui.md) for the Docker command and connection steps.

## Kaggle

Kaggle notebooks do **not** expose arbitrary ports to the public internet. The
server is meant to run on a machine you control, or on a Kaggle CPU session with
a tunnel:

```bash
# inside a Kaggle CPU notebook, after installing requirements-serve.txt
python serve_kalia.py --models kalia-v031 --host 0.0.0.0 --port 8000 --api-key "$KALIA_API_KEY" &
cloudflared tunnel --url http://127.0.0.1:8000
```

A tunnel publishes the server. Use `--api-key`, do not paste the URL publicly,
and remember that the Kaggle session ends. The free CPU quota is for data work,
not a permanent hosting service.

## Tests

```bash
python -m pytest -q test_serve_kalia.py
```

The tests use a deterministic fake engine. They exercise request parsing,
prompt rendering, stop handling, auth, and OpenAI chunk shapes **without
loading any weights or running the model**. Per the project rule, real model
inference belongs on Kaggle, not the developer laptop.

### Real-model smoke — 2026-12-04

Kernel **subhajitlucky/kalia-serve-smoke** (Kaggle CPU, 4 cores,
`torch 2.11.0+cpu`) loaded both checkpoints and returned `ok: true`.

| check | result |
|---|---:|
| both checkpoints loaded | 58M + 150M |
| load time, both | 22.6 s |
| 58M completion, 12 greedy tokens | 0.63 s |
| 150M completion, 8 greedy tokens | 0.85 s |
| 58M chat, 12 greedy tokens | 0.43 s |
| streaming chat | 11 chunks + `[DONE]` |
| playground SSE | text + `[DONE]` |

The 58M chat reply was:

> `- The name of the person who is in charge of the`

That is not an answer to “Hello”. It is the base model continuing the text. The
smoke proves the pipe, not the capability. No GPU quota was used.

The run is reproducible from `tools/kalia_serve_smoke_kernel.py`.

### Cached smoke — 2026-12-04

Kernel **subhajitlucky/kalia-serve-smoke** version 4, commit `f0b2b13`, with
the KV cache on (the new default):

| check | result |
|---|---:|
| both checkpoints loaded, cache active | 58M + 150M, 21.2 s |
| cached vs recomputed greedy text | identical on both |
| 58M completion, 12 tokens | 0.39 s |
| 150M completion, 8 tokens | 0.52 s |
| 58M chat, 12 tokens | 0.27 s |
| streaming chat | 11 chunks + `[DONE]` |
| playground SSE | text + `[DONE]` |

Both paths produced `, there was a little girl named Lily` from
“Once upon a time”. The cache changes speed, not the answer. `--no-kv-cache`
still selects the old recompute path.

## Design notes

- **One model lock.** Generation is serialized because the model is a single
  PyTorch module. A queue is fine for a personal playground; it is not a
  throughput server.
- **Incremental UTF-8 decoding.** GPT-2 BPE tokens can split a multi-byte
  character. The server buffers bytes, not token strings.
- **Stop buffering.** A stop sequence can span tokens. The server holds back a
  possible prefix so the stop text never leaks into the answer.
- **No hidden system prompt.** The chat template is visible in the code and in
  the playground notice. There is no injected "You are a helpful assistant."
- **No tools, no retrieval, no borrowed inference.** The server only calls the
  checkpoint you loaded.
