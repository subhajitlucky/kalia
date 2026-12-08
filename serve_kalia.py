"""KALIA's own OpenAI-compatible server and browser playground.

This file does not change the model. It only puts a door on it.

Usage:
    python serve_kalia.py --models kalia-v031
    python serve_kalia.py --models kalia-v031,kalia-v150
    python serve_kalia.py --models kalia-v031 --device cpu --port 8000

Endpoints:
    GET  /                     browser playground
    GET  /health               liveness + load errors
    GET  /api/config           model metadata for the playground
    POST /api/generate         streaming SSE used by the playground
    GET  /v1/models            OpenAI-style model list
    POST /v1/completions       OpenAI-style text completion
    POST /v1/chat/completions  OpenAI-style chat completion

Honesty note: both KALIA checkpoints are base language models. They continue
text. They are not instruction-tuned assistants. The chat endpoint sends the
last message as a plain continuation; if ``--adapter`` loads the X56 LoRA it
uses the ``User:`` / ``Assistant:`` format instead. Neither path makes the
base model follow instructions.
"""

import argparse
import codecs
import json
import logging
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import tiktoken  # noqa: E402

from kv_cache import KVCache  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402

log = logging.getLogger("kalia.serve")

DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_MAX_TOKENS = 128
DEFAULT_TOP_K = 200
DEFAULT_TEMPERATURE = 0.8


# ---------------------------------------------------------------------------
# model registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    repo: str | None
    format: str  # "ckpt" or "safetensors"
    params: int
    context_len: int
    description: str
    private: bool = False
    checkpoint: str | None = None
    config: str | None = None
    chat_template: str = "plain"


DEFAULT_SPECS: dict[str, ModelSpec] = {
    "kalia-v031": ModelSpec(
        id="kalia-v031",
        label="KALIA v0.3.1 (58M)",
        repo="kalia-lm/kalia-v031",
        format="safetensors",
        params=57_856_256,
        context_len=1024,
        description=(
            "Public 58M from-scratch base. Text continuer, not an assistant. "
            "Held-out loss 2.7579."
        ),
        chat_template="plain",
    ),
    "kalia-v150": ModelSpec(
        id="kalia-v150",
        label="KALIA X64 (150M research)",
        repo="kalia-lm/kalia-v150-run",
        format="ckpt",
        params=147_803_904,
        context_len=1024,
        description=(
            "Private 150M research base. Text continuer, not an assistant. "
            "Held-out loss 2.5906; S-2 promotion gate failed."
        ),
        private=True,
        chat_template="plain",
    ),
}


def parse_model_ids(value: str) -> list[str]:
    ids = [part.strip() for part in value.split(",") if part.strip()]
    if not ids:
        raise SystemExit("--models must name at least one model")
    unknown = [model_id for model_id in ids if model_id not in DEFAULT_SPECS]
    if unknown:
        raise SystemExit(
            f"unknown model(s): {', '.join(unknown)}. "
            f"Known: {', '.join(DEFAULT_SPECS)}"
        )
    return ids


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")
    return device


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise SystemExit(f"unknown dtype {name!r}; choose {', '.join(mapping)}") from exc


class Registry:
    """Loaded engines plus the failures of the ones that did not load."""

    def __init__(
        self,
        specs: list[ModelSpec],
        *,
        device: torch.device,
        dtype: torch.dtype,
        hf_token: str | None = None,
        adapter: str | None = None,
        adapter_model: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        use_kv_cache: bool = False,
    ) -> None:
        self.specs = {spec.id: spec for spec in specs}
        self.device = device
        self.dtype = dtype
        self.hf_token = hf_token
        self.adapter = adapter
        self.adapter_model = adapter_model or (specs[0].id if adapter else None)
        self.max_new_tokens = max_new_tokens
        self.use_kv_cache = use_kv_cache
        self.engines: dict[str, "KaliaEngine"] = {}
        self.errors: dict[str, str] = {}
        self.load_seconds: dict[str, float] = {}

    def load_all(self) -> None:
        for spec in self.specs.values():
            started = time.time()
            log.info("loading %s ...", spec.id)
            try:
                engine = load_engine(
                    spec,
                    device=self.device,
                    dtype=self.dtype,
                    hf_token=self.hf_token,
                    adapter=self.adapter if self.adapter_model == spec.id else None,
                    max_new_tokens=self.max_new_tokens,
                    use_kv_cache=self.use_kv_cache,
                )
            except Exception as exc:  # keep the other model serving
                self.errors[spec.id] = f"{type(exc).__name__}: {exc}"
                log.exception("could not load %s", spec.id)
                continue
            self.engines[spec.id] = engine
            self.load_seconds[spec.id] = time.time() - started
            log.info(
                "loaded %s: %.1fM params, %.1fs, device=%s",
                spec.id,
                engine.parameter_count / 1e6,
                self.load_seconds[spec.id],
                self.device,
            )

    def get(self, model_id: str | None) -> "KaliaEngine | None":
        if model_id:
            return self.engines.get(model_id)
        if len(self.engines) == 1:
            return next(iter(self.engines.values()))
        default = self.default_model()
        return self.engines.get(default) if default else None

    def default_model(self) -> str | None:
        for model_id in self.specs:
            if model_id in self.engines:
                return model_id
        return None

    def list_models(self) -> list[dict[str, Any]]:
        created = 0
        data = []
        for spec in self.specs.values():
            engine = self.engines.get(spec.id)
            item: dict[str, Any] = {
                "id": spec.id,
                "object": "model",
                "created": created,
                "owned_by": "kalia",
                "name": spec.label,
                "label": spec.label,
                "description": spec.description,
                "parameters": engine.parameter_count if engine else spec.params,
                "context_length": engine.context_len if engine else spec.context_len,
                "private": spec.private,
                "loaded": engine is not None,
            }
            if spec.id in self.errors:
                item["error"] = self.errors[spec.id]
            data.append(item)
        return data


# ---------------------------------------------------------------------------
# prompt rendering and stop handling
# ---------------------------------------------------------------------------


def normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        stops = [stop]
    else:
        stops = [str(item) for item in stop]
    seen: set[str] = set()
    out: list[str] = []
    for item in stops:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                kind = item.get("type")
                if kind in (None, "text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def message_field(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


def render_chat(messages: list[Any], template: str = "kalia") -> str:
    """Render messages into the continuation format the base model expects."""
    if template == "plain":
        return "\n\n".join(
            content_to_text(message_field(message, "content")).strip()
            for message in messages
        ) + "\n"

    parts: list[str] = []
    for message in messages:
        role = str(message_field(message, "role", "user")).lower()
        content = content_to_text(message_field(message, "content")).strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"System: {content}\n")
        elif role == "assistant":
            parts.append(f"Assistant: {content}\n")
        elif role == "tool":
            parts.append(f"Tool: {content}\n")
        else:
            parts.append(f"User: {content}\n")
    parts.append("Assistant: ")
    return "".join(parts)


class IncrementalTokenDecoder:
    """Turn token ids into text without splitting UTF-8 bytes."""

    def __init__(self, encoding: Any) -> None:
        self.encoding = encoding
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id: int) -> str:
        try:
            raw = self.encoding.decode_single_token_bytes(token_id)
        except Exception:
            raw = self.encoding.decode([token_id]).encode("utf-8", "replace")
        return self.decoder.decode(raw)

    def flush(self) -> str:
        return self.decoder.decode(b"", final=True)


class StopBuffer:
    """Emit text while holding back a possible partial stop sequence."""

    def __init__(self, stops: list[str]) -> None:
        self.stops = [stop for stop in stops if stop]
        self.max_len = max((len(stop) for stop in self.stops), default=0)
        self.pending = ""
        self.stopped = False

    def _earliest(self) -> int | None:
        indexes = [self.pending.find(stop) for stop in self.stops]
        indexes = [index for index in indexes if index >= 0]
        return min(indexes) if indexes else None

    def push(self, text: str) -> str:
        if self.stopped or not text:
            return ""
        self.pending += text
        index = self._earliest()
        if index is not None:
            out = self.pending[:index]
            self.pending = ""
            self.stopped = True
            return out
        hold = max(0, self.max_len - 1)
        if len(self.pending) <= hold:
            return ""
        out = self.pending[:-hold] if hold else self.pending
        self.pending = self.pending[-hold:] if hold else ""
        return out

    def flush(self) -> str:
        if self.stopped:
            return ""
        index = self._earliest()
        if index is not None:
            out = self.pending[:index]
            self.pending = ""
            self.stopped = True
            return out
        out = self.pending
        self.pending = ""
        return out


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------


class KaliaEngine:
    def __init__(
        self,
        spec: ModelSpec,
        model: GPT,
        encoding: Any,
        device: torch.device,
        *,
        step: int | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        chat_template: str | None = None,
        use_kv_cache: bool = False,
    ) -> None:
        self.spec = spec
        self.model = model
        self.encoding = encoding
        self.device = device
        self.step = step
        self.max_new_tokens = max_new_tokens
        self.chat_template = chat_template or spec.chat_template
        self.context_len = int(model.cfg.context_len)
        self.eos_id = 50256
        self.parameter_count = sum(p.numel() for p in model.parameters())
        self.kv_cache_active = bool(use_kv_cache and model.supports_kv_cache())
        if use_kv_cache and not self.kv_cache_active:
            log.warning(
                "%s: KV cache requested but this configuration is not "
                "supported; falling back to full recompute",
                spec.id,
            )
        self.lock = threading.Lock()

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self.encoding.decode(ids)

    def _sample_next(
        self,
        logits: torch.Tensor,
        generated: list[int],
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        generator: torch.Generator | None,
        frequency_penalty: float,
        presence_penalty: float,
    ) -> int:
        logits = logits.float()
        if frequency_penalty or presence_penalty:
            counts: dict[int, int] = {}
            for token_id in generated:
                counts[token_id] = counts.get(token_id, 0) + 1
            for token_id, count in counts.items():
                logits[0, token_id] -= (
                    frequency_penalty * count + presence_penalty
                )

        if temperature <= 0:
            return int(torch.argmax(logits, dim=-1).item())

        logits = logits / max(float(temperature), 1e-6)
        if top_k and top_k > 0:
            k = min(int(top_k), logits.size(-1))
            kth = torch.topk(logits, k, dim=-1).values[:, [-1]]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p is not None and 0 < float(top_p) < 1:
            sorted_logits, sorted_indices = torch.sort(
                logits, descending=True, dim=-1
            )
            probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            remove = cumulative > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(
                1, sorted_indices, sorted_logits
            )
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def generate_events(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = DEFAULT_TEMPERATURE,
        top_k: int | None = DEFAULT_TOP_K,
        top_p: float | None = 1.0,
        stop: str | list[str] | None = None,
        seed: int | None = None,
        frequency_penalty: float | None = 0.0,
        presence_penalty: float | None = 0.0,
    ) -> Iterator[dict[str, Any]]:
        requested = DEFAULT_MAX_TOKENS if max_new_tokens is None else int(max_new_tokens)
        max_new = max(1, min(requested, self.max_new_tokens))
        temperature = DEFAULT_TEMPERATURE if temperature is None else float(temperature)
        top_k = DEFAULT_TOP_K if top_k is None else int(top_k)
        top_p = 1.0 if top_p is None else float(top_p)
        frequency_penalty = float(frequency_penalty or 0.0)
        presence_penalty = float(presence_penalty or 0.0)
        stops = normalize_stop(stop)

        prompt_ids = self.encode(prompt)
        if not prompt_ids:
            prompt_ids = [self.eos_id]
        if len(prompt_ids) > self.context_len - 1:
            prompt_ids = prompt_ids[-(self.context_len - 1):]

        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": 0,
            "total_tokens": len(prompt_ids),
        }
        yield {
            "type": "start",
            "prompt_tokens": len(prompt_ids),
            "max_new_tokens": max_new,
        }

        generated: list[int] = []
        finish_reason = "length"
        eos_hit = False
        stop_hit = False
        decoder = IncrementalTokenDecoder(self.encoding)
        stop_buffer = StopBuffer(stops)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) & 0xFFFFFFFF)

        with self.lock, torch.no_grad():
            idx = torch.tensor(
                [prompt_ids], dtype=torch.long, device=self.device
            )
            cache = None
            logits = None
            if self.kv_cache_active:
                max_len = min(self.context_len, len(prompt_ids) + max_new)
                cfg = self.model.cfg
                cache = KVCache(
                    n_layer=cfg.n_layer,
                    batch=1,
                    n_kv_head=cfg.n_kv_head or cfg.n_head,
                    head_dim=cfg.n_embd // cfg.n_head,
                    max_len=max_len,
                    dtype=next(self.model.parameters()).dtype,
                    device=self.device,
                )
                logits = self.model.forward_with_cache(idx, cache)

            for _ in range(max_new):
                if logits is None:
                    logits, _ = self.model(idx[:, -self.context_len:])
                next_id = self._sample_next(
                    logits[:, -1, :],
                    generated,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty,
                )
                if next_id == self.eos_id:
                    eos_hit = True
                    break

                generated.append(next_id)
                token = torch.tensor(
                    [[next_id]], dtype=torch.long, device=self.device
                )
                text = decoder.push(next_id)
                if text:
                    emit = stop_buffer.push(text)
                    if emit:
                        yield {"type": "text", "text": emit}
                    if stop_buffer.stopped:
                        stop_hit = True
                        break

                if cache is not None:
                    if len(generated) >= max_new:
                        break
                    if cache.remaining <= 0:
                        # Recompute the rolling window once the fixed cache is full.
                        idx = torch.tensor(
                            [(prompt_ids + generated)[-self.context_len:]],
                            dtype=torch.long,
                            device=self.device,
                        )
                        cache = None
                        logits = None
                    else:
                        logits = self.model.forward_with_cache(token, cache)
                else:
                    idx = torch.cat((idx, token), dim=1)
                    logits = None

            if not stop_hit:
                tail = decoder.flush()
                if tail:
                    emit = stop_buffer.push(tail)
                    if emit:
                        yield {"type": "text", "text": emit}
                    stop_hit = stop_buffer.stopped
            if not stop_hit:
                emit = stop_buffer.flush()
                if emit:
                    yield {"type": "text", "text": emit}
                stop_hit = stop_buffer.stopped

        if eos_hit or stop_hit:
            finish_reason = "stop"
        usage["completion_tokens"] = len(generated)
        usage["total_tokens"] = usage["prompt_tokens"] + len(generated)
        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
            "usage": usage,
        }


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _download(repo: str | None, filename: str, hf_token: str | None) -> Path:
    if not repo:
        raise ValueError(f"no local path and no HF repo for {filename}")
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            token=hf_token or None,
        )
    )


def _clean_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


def _config_from_dict(raw: dict[str, Any]) -> GPTConfig:
    fields = set(GPTConfig.__dataclass_fields__)
    return GPTConfig(**{key: value for key, value in raw.items() if key in fields})


def load_engine(
    spec: ModelSpec,
    *,
    device: torch.device,
    dtype: torch.dtype,
    hf_token: str | None = None,
    adapter: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    use_kv_cache: bool = False,
) -> KaliaEngine:
    step: int | None = None
    if spec.format == "ckpt":
        if spec.checkpoint:
            path = Path(spec.checkpoint)
            if path.is_dir():
                path = path / "ckpt.pt"
        else:
            path = _download(spec.repo, "checkpoints/ckpt.pt", hf_token)
        try:
            payload = torch.load(
                path, map_location="cpu", weights_only=False, mmap=True
            )
        except (TypeError, RuntimeError):  # older torch / non-zip checkpoint
            payload = torch.load(path, map_location="cpu", weights_only=False)
        raw_config = payload.get("config", {})
        if isinstance(raw_config, dict) and "model" in raw_config:
            raw_config = raw_config["model"]
        state = payload.get("model") or payload.get("state_dict") or payload
        step = payload.get("step")
    elif spec.format == "safetensors":
        from safetensors.torch import load_file

        checkpoint_path = Path(spec.checkpoint) if spec.checkpoint else None
        if checkpoint_path and checkpoint_path.is_dir():
            config_path = (
                Path(spec.config)
                if spec.config
                else checkpoint_path / "config.json"
            )
            weight_path = checkpoint_path / "model.safetensors"
        else:
            config_path = (
                Path(spec.config)
                if spec.config
                else _download(spec.repo, "config.json", hf_token)
            )
            weight_path = (
                checkpoint_path
                if checkpoint_path
                else _download(spec.repo, "model.safetensors", hf_token)
            )
        raw_config = json.loads(config_path.read_text())
        state = load_file(str(weight_path))
    else:
        raise ValueError(f"unknown checkpoint format {spec.format!r}")

    if not isinstance(raw_config, dict):
        raise ValueError(f"bad config in {spec.id}: {type(raw_config).__name__}")
    if not isinstance(state, dict):
        raise ValueError(f"bad state dict in {spec.id}: {type(state).__name__}")

    model = GPT(_config_from_dict(raw_config))
    missing, unexpected = model.load_state_dict(
        _clean_state_dict(state), strict=False
    )
    if missing or unexpected:
        raise ValueError(
            f"{spec.id}: checkpoint mismatch; missing={missing[:5]} "
            f"unexpected={unexpected[:5]}"
        )

    if adapter:
        from edit_compiler import apply_lora

        adapter_path = Path(adapter)
        if not adapter_path.exists():
            raise FileNotFoundError(f"adapter not found: {adapter_path}")
        payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
        rank = int(payload.get("rank", 32))
        alpha = int(payload.get("alpha", rank))
        apply_lora(model, rank, alpha)
        loaded = model.load_state_dict(payload["lora"], strict=False)
        if loaded.unexpected_keys:
            raise ValueError(f"adapter keys did not match: {loaded.unexpected_keys[:5]}")

    model.to(device=device, dtype=dtype)
    model.eval()
    encoding = tiktoken.get_encoding("gpt2")
    return KaliaEngine(
        spec,
        model,
        encoding,
        device,
        step=step,
        max_new_tokens=max_new_tokens,
        chat_template="kalia" if adapter else spec.chat_template,
        use_kv_cache=use_kv_cache,
    )


# ---------------------------------------------------------------------------
# HTTP app
# ---------------------------------------------------------------------------


def default_playground_path() -> Path:
    return ROOT / "web" / "playground.html"


def load_playground(path: str | Path | None = None) -> str:
    target = Path(path) if path else default_playground_path()
    if target.exists():
        return target.read_text()
    return (
        "<!doctype html><meta charset='utf-8'><title>KALIA</title>"
        "<body style='font-family:system-ui;background:#0b0d10;color:#f4efe6'>"
        "<h1>KALIA</h1><p>Playground file is missing. "
        "The API is still available at <code>/v1</code>.</p></body>"
    )


def create_app(
    registry: Registry,
    *,
    api_key: str | None = None,
    playground_path: str | Path | None = None,
) -> Any:
    try:
        from fastapi import FastAPI, Request
        from fastapi.exceptions import RequestValidationError
        from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
        from pydantic import BaseModel, ConfigDict
    except ImportError as exc:  # pragma: no cover - exercised by the CLI
        raise RuntimeError(
            "FastAPI is not installed. Run: pip install -r requirements-serve.txt"
        ) from exc

    class CompletionRequest(BaseModel):
        model_config = ConfigDict(extra="allow")
        model: str | None = None
        prompt: str | None = None
        suffix: str | None = None
        max_tokens: int | None = None
        max_completion_tokens: int | None = None
        temperature: float | None = DEFAULT_TEMPERATURE
        top_p: float | None = 1.0
        top_k: int | None = DEFAULT_TOP_K
        n: int | None = 1
        stream: bool | None = False
        stop: str | list[str] | None = None
        seed: int | None = None
        frequency_penalty: float | None = 0.0
        presence_penalty: float | None = 0.0
        stream_options: dict[str, Any] | None = None

    class ChatMessage(BaseModel):
        model_config = ConfigDict(extra="allow")
        role: str
        content: Any = None
        name: str | None = None

    class ChatRequest(BaseModel):
        model_config = ConfigDict(extra="allow")
        model: str | None = None
        messages: list[ChatMessage]
        max_tokens: int | None = None
        max_completion_tokens: int | None = None
        temperature: float | None = DEFAULT_TEMPERATURE
        top_p: float | None = 1.0
        top_k: int | None = DEFAULT_TOP_K
        n: int | None = 1
        stream: bool | None = False
        stop: str | list[str] | None = None
        seed: int | None = None
        frequency_penalty: float | None = 0.0
        presence_penalty: float | None = 0.0
        stream_options: dict[str, Any] | None = None

    class GenerateRequest(BaseModel):
        model_config = ConfigDict(extra="allow")
        model: str | None = None
        prompt: str = ""
        mode: str = "continue"
        max_new_tokens: int | None = DEFAULT_MAX_TOKENS
        temperature: float | None = DEFAULT_TEMPERATURE
        top_k: int | None = DEFAULT_TOP_K
        top_p: float | None = 1.0
        seed: int | None = None
        stop: str | list[str] | None = None
        stream: bool | None = True
        frequency_penalty: float | None = 0.0
        presence_penalty: float | None = 0.0

    app = FastAPI(
        title="KALIA",
        description="From-scratch language model, served locally.",
        version="0.1.0",
    )
    app.state.registry = registry
    playground_html = load_playground(playground_path)

    def error(
        status: int,
        message: str,
        *,
        param: str | None = None,
        code: str | None = None,
        kind: str = "invalid_request_error",
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={
                "error": {
                    "message": message,
                    "type": kind,
                    "param": param,
                    "code": code,
                }
            },
        )

    def check_auth(request: Request) -> JSONResponse | None:
        if not api_key:
            return None
        header = request.headers.get("authorization", "")
        expected = f"Bearer {api_key}"
        if header != expected:
            return error(
                401,
                "Invalid API key.",
                code="invalid_api_key",
            )
        return None

    def engine_for(model_id: str | None) -> tuple[KaliaEngine | None, JSONResponse | None]:
        engine = registry.get(model_id)
        if engine is not None:
            return engine, None
        requested = model_id or "(none)"
        message = f"Model {requested!r} is not loaded."
        if model_id in registry.errors:
            message += f" Load error: {registry.errors[model_id]}"
        return None, error(404, message, param="model", code="model_not_found")

    def max_tokens_for(request: Any) -> int:
        value = getattr(request, "max_completion_tokens", None)
        if value is None:
            value = getattr(request, "max_tokens", None)
        return DEFAULT_MAX_TOKENS if value is None else int(value)

    def stops_for(
        request: Any, *, chat: bool = False, template: str = "kalia"
    ) -> list[str]:
        stops = normalize_stop(getattr(request, "stop", None))
        if chat and template == "kalia":
            for default_stop in ("\nUser:", "\nSystem:"):
                if default_stop not in stops:
                    stops.append(default_stop)
        return stops

    def collect(events: Iterator[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        parts: list[str] = []
        done: dict[str, Any] = {
            "finish_reason": "length",
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        }
        for event in events:
            if event["type"] == "text":
                parts.append(event["text"])
            elif event["type"] == "done":
                done = event
        return "".join(parts), done

    def sse(payload: dict[str, Any] | str) -> str:
        if isinstance(payload, str):
            return f"data: {payload}\n\n"
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def stream_headers() -> dict[str, str]:
        return {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }

    def stream_completion(
        engine: KaliaEngine,
        prompt: str,
        request: CompletionRequest,
        stop: list[str],
    ) -> Iterator[str]:
        completion_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        finish_reason = "length"
        include_usage = bool(
            (request.stream_options or {}).get("include_usage")
        )
        try:
            for event in engine.generate_events(
                prompt,
                max_new_tokens=max_tokens_for(request),
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                stop=stop,
                seed=request.seed,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
            ):
                if event["type"] == "text":
                    yield sse(
                        {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": engine.spec.id,
                            "choices": [
                                {
                                    "text": event["text"],
                                    "index": 0,
                                    "logprobs": None,
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                elif event["type"] == "done":
                    usage = event["usage"]
                    finish_reason = event["finish_reason"]
            yield sse(
                {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": engine.spec.id,
                    "choices": [
                        {
                            "text": "",
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
            )
            if include_usage:
                yield sse(
                    {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": engine.spec.id,
                        "choices": [],
                        "usage": usage,
                    }
                )
            yield sse("[DONE]")
        except Exception as exc:  # pragma: no cover - network/runtime failure
            log.exception("streaming completion failed")
            yield sse(
                {
                    "error": {
                        "message": str(exc),
                        "type": "server_error",
                        "param": None,
                        "code": None,
                    }
                }
            )
            yield sse("[DONE]")

    def stream_chat(
        engine: KaliaEngine,
        prompt: str,
        request: ChatRequest,
        stop: list[str],
    ) -> Iterator[str]:
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        finish_reason = "length"
        include_usage = bool(
            (request.stream_options or {}).get("include_usage")
        )
        try:
            yield sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.spec.id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant"},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            first_text = True
            for event in engine.generate_events(
                prompt,
                max_new_tokens=max_tokens_for(request),
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                stop=stop,
                seed=request.seed,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
            ):
                if event["type"] == "text":
                    text = event["text"]
                    if first_text:
                        text = text.lstrip()
                        if not text:
                            continue
                        first_text = False
                    yield sse(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.spec.id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                elif event["type"] == "done":
                    usage = event["usage"]
                    finish_reason = event["finish_reason"]
            yield sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.spec.id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }
                    ],
                }
            )
            if include_usage:
                yield sse(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.spec.id,
                        "choices": [],
                        "usage": usage,
                    }
                )
            yield sse("[DONE]")
        except Exception as exc:  # pragma: no cover - network/runtime failure
            log.exception("streaming chat failed")
            yield sse(
                {
                    "error": {
                        "message": str(exc),
                        "type": "server_error",
                        "param": None,
                        "code": None,
                    }
                }
            )
            yield sse("[DONE]")

    def stream_playground(
        engine: KaliaEngine,
        prompt: str,
        request: GenerateRequest,
        stop: list[str],
    ) -> Iterator[str]:
        try:
            for event in engine.generate_events(
                prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                stop=stop,
                seed=request.seed,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
            ):
                if event["type"] == "start":
                    yield sse(
                        {
                            "type": "start",
                            "prompt_tokens": event["prompt_tokens"],
                        }
                    )
                elif event["type"] == "text":
                    yield sse({"type": "text", "text": event["text"]})
                elif event["type"] == "done":
                    yield sse(
                        {
                            "type": "done",
                            "finish_reason": event["finish_reason"],
                            "usage": event["usage"],
                        }
                    )
            yield sse("[DONE]")
        except Exception as exc:  # pragma: no cover - network/runtime failure
            log.exception("playground stream failed")
            yield sse({"type": "error", "message": str(exc)})
            yield sse("[DONE]")

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error(
            400,
            f"Invalid request: {exc.errors()[:2]}",
            code="invalid_request",
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(playground_html)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok" if registry.engines else "degraded",
            "device": str(registry.device),
            "models": registry.list_models(),
            "errors": registry.errors,
        }

    @app.get("/api/config")
    def api_config() -> dict[str, Any]:
        return {
            "name": "KALIA",
            "version": "0.1.0",
            "device": str(registry.device),
            "auth_required": bool(api_key),
            "default_model": registry.default_model(),
            "models": registry.list_models(),
        }

    @app.post("/api/generate")
    def api_generate(request: Request, body: GenerateRequest) -> Any:
        denied = check_auth(request)
        if denied:
            return denied
        engine, missing = engine_for(body.model)
        if missing:
            return missing
        assert engine is not None

        mode = (body.mode or "continue").lower()
        if mode == "chat":
            prompt = render_chat(
                [{"role": "user", "content": body.prompt}],
                engine.chat_template,
            )
            stop = stops_for(body, chat=True, template=engine.chat_template)
        else:
            prompt = body.prompt
            stop = stops_for(body)

        if body.stream is False:
            text, done = collect(
                engine.generate_events(
                    prompt,
                    max_new_tokens=body.max_new_tokens,
                    temperature=body.temperature,
                    top_k=body.top_k,
                    top_p=body.top_p,
                    stop=stop,
                    seed=body.seed,
                    frequency_penalty=body.frequency_penalty,
                    presence_penalty=body.presence_penalty,
                )
            )
            if mode == "chat":
                text = text.strip()
            return {
                "model": engine.spec.id,
                "text": text,
                "finish_reason": done["finish_reason"],
                "usage": done["usage"],
            }

        return StreamingResponse(
            stream_playground(engine, prompt, body, stop),
            media_type="text/event-stream",
            headers=stream_headers(),
        )

    @app.get("/v1/models")
    def list_models(request: Request) -> Any:
        denied = check_auth(request)
        if denied:
            return denied
        loaded = [item for item in registry.list_models() if item["loaded"]]
        return {"object": "list", "data": loaded}

    @app.get("/v1/models/{model_id}")
    def get_model(request: Request, model_id: str) -> Any:
        denied = check_auth(request)
        if denied:
            return denied
        for item in registry.list_models():
            if item["id"] == model_id:
                return item
        return error(
            404,
            f"Model {model_id!r} is not loaded.",
            param="model",
            code="model_not_found",
        )

    @app.post("/v1/completions")
    def completions(request: Request, body: CompletionRequest) -> Any:
        denied = check_auth(request)
        if denied:
            return denied
        if body.n is not None and body.n > 1:
            return error(
                400,
                "Only n=1 is supported.",
                param="n",
                code="unsupported_parameter",
            )
        if body.prompt is None:
            return error(
                400,
                "prompt is required.",
                param="prompt",
                code="missing_parameter",
            )
        engine, missing = engine_for(body.model)
        if missing:
            return missing
        assert engine is not None
        stop = stops_for(body)
        if body.stream:
            return StreamingResponse(
                stream_completion(engine, body.prompt, body, stop),
                media_type="text/event-stream",
                headers=stream_headers(),
            )
        text, done = collect(
            engine.generate_events(
                body.prompt,
                max_new_tokens=max_tokens_for(body),
                temperature=body.temperature,
                top_k=body.top_k,
                top_p=body.top_p,
                stop=stop,
                seed=body.seed,
                frequency_penalty=body.frequency_penalty,
                presence_penalty=body.presence_penalty,
            )
        )
        return {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": engine.spec.id,
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": done["finish_reason"],
                }
            ],
            "usage": done["usage"],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(request: Request, body: ChatRequest) -> Any:
        denied = check_auth(request)
        if denied:
            return denied
        if body.n is not None and body.n > 1:
            return error(
                400,
                "Only n=1 is supported.",
                param="n",
                code="unsupported_parameter",
            )
        if not body.messages:
            return error(
                400,
                "messages must not be empty.",
                param="messages",
                code="missing_parameter",
            )
        engine, missing = engine_for(body.model)
        if missing:
            return missing
        assert engine is not None
        prompt = render_chat(body.messages, engine.chat_template)
        stop = stops_for(body, chat=True, template=engine.chat_template)
        if body.stream:
            return StreamingResponse(
                stream_chat(engine, prompt, body, stop),
                media_type="text/event-stream",
                headers=stream_headers(),
            )
        text, done = collect(
            engine.generate_events(
                prompt,
                max_new_tokens=max_tokens_for(body),
                temperature=body.temperature,
                top_k=body.top_k,
                top_p=body.top_p,
                stop=stop,
                seed=body.seed,
                frequency_penalty=body.frequency_penalty,
                presence_penalty=body.presence_penalty,
            )
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": engine.spec.id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text.strip()},
                    "finish_reason": done["finish_reason"],
                }
            ],
            "usage": done["usage"],
        }

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default="kalia-v031,kalia-v150",
        help="comma-separated model ids (default: kalia-v031,kalia-v150)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda, or a torch device string (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="inference dtype (default: float32)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("KALIA_API_KEY"),
        help="optional bearer token; defaults to $KALIA_API_KEY",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face token for the private 150M repo; defaults to $HF_TOKEN",
    )
    parser.add_argument(
        "--v031-ckpt",
        default=None,
        help="local v0.3.1 directory or model.safetensors",
    )
    parser.add_argument("--v150-ckpt", default=None, help="local 150M ckpt.pt")
    parser.add_argument("--adapter", default=None, help="optional LoRA adapter .pt")
    parser.add_argument(
        "--adapter-model",
        default=None,
        help="which model id receives --adapter (default: first --models entry)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="hard cap per request (default: 512)",
    )
    parser.add_argument(
        "--kv-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="incremental KV cache (default: on; --no-kv-cache recomputes)",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error"],
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    specs = [DEFAULT_SPECS[model_id] for model_id in parse_model_ids(args.models)]
    overrides = {
        "kalia-v031": args.v031_ckpt,
        "kalia-v150": args.v150_ckpt,
    }
    specs = [
        replace(spec, checkpoint=overrides[spec.id])
        if overrides.get(spec.id)
        else spec
        for spec in specs
    ]

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype)
    registry = Registry(
        specs,
        device=device,
        dtype=dtype,
        hf_token=args.hf_token,
        adapter=args.adapter,
        adapter_model=args.adapter_model,
        max_new_tokens=args.max_new_tokens,
        use_kv_cache=args.kv_cache,
    )
    registry.load_all()
    if not registry.engines:
        for model_id, message in registry.errors.items():
            print(f"{model_id}: {message}", file=sys.stderr)
        raise SystemExit("no models loaded; see the errors above")

    app = create_app(registry, api_key=args.api_key)

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - CLI path
        raise SystemExit(
            "uvicorn is not installed. Run: pip install -r requirements-serve.txt"
        ) from exc

    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print()
    print(f"KALIA playground:  http://{shown_host}:{args.port}/")
    print(f"OpenAI base URL:   http://{shown_host}:{args.port}/v1")
    if args.api_key:
        print("Auth:              Bearer token required")
    print()
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
