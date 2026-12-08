"""Incremental KV cache tests. Tiny random models only; no real weights."""

from __future__ import annotations

import pytest
import torch

from kv_cache import KVCache
from model import GPT, GPTConfig, apply_rope
from serve_kalia import DEFAULT_SPECS, KaliaEngine


def tiny_model(**overrides) -> GPT:
    values = dict(
        vocab_size=64,
        n_layer=2,
        n_head=4,
        n_embd=32,
        context_len=32,
        dropout=0.0,
        qk_norm=True,
        logit_softcap=30.0,
    )
    values.update(overrides)
    torch.manual_seed(0)
    model = GPT(GPTConfig(**values))
    model.eval()
    return model


def make_cache(model: GPT, max_len: int = 32) -> KVCache:
    cfg = model.cfg
    return KVCache(
        n_layer=cfg.n_layer,
        batch=1,
        n_kv_head=cfg.n_kv_head or cfg.n_head,
        head_dim=cfg.n_embd // cfg.n_head,
        max_len=max_len,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )


def test_prefill_matches_full_forward() -> None:
    model = tiny_model()
    ids = torch.randint(0, 64, (1, 9))
    with torch.no_grad():
        full, _ = model(ids)
        cache = make_cache(model)
        cached = model.forward_with_cache(ids, cache)

    assert cached.shape == full.shape
    assert cache.seen == 9
    assert torch.allclose(cached, full, atol=1e-5, rtol=1e-4)


def test_decode_matches_recompute_at_every_step() -> None:
    model = tiny_model()
    ids = torch.randint(0, 64, (1, 6))
    extra = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        cache = make_cache(model)
        model.forward_with_cache(ids, cache)
        seq = ids
        for index in range(extra.size(1)):
            token = extra[:, index:index + 1]
            seq = torch.cat((seq, token), dim=1)
            full, _ = model(seq)
            step = model.forward_with_cache(token, cache)
            assert torch.allclose(
                step[:, -1], full[:, -1], atol=1e-4, rtol=1e-4
            )


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_kv_head": 2},
        {"nope_interval": 2},
        {"qk_norm": False, "logit_softcap": 0.0},
    ],
)
def test_variants_match_full_forward(overrides: dict) -> None:
    model = tiny_model(**overrides)
    ids = torch.randint(0, 64, (1, 7))
    token = torch.randint(0, 64, (1, 1))
    with torch.no_grad():
        full, _ = model(ids)
        cache = make_cache(model)
        cached = model.forward_with_cache(ids, cache)
        full_next, _ = model(torch.cat((ids, token), dim=1))
        step = model.forward_with_cache(token, cache)

    assert torch.allclose(cached, full, atol=1e-5, rtol=1e-4)
    assert torch.allclose(step[:, -1], full_next[:, -1], atol=1e-4, rtol=1e-4)


def test_apply_rope_offset_is_absolute_position() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 2, 10, 8)
    cos = torch.randn(32, 4)
    sin = torch.randn(32, 4)

    full = apply_rope(x, cos, sin)
    for offset in (0, 3, 9):
        part = apply_rope(x[:, :, offset:offset + 1], cos, sin, offset)
        assert torch.allclose(part, full[:, :, offset:offset + 1])

    with pytest.raises(ValueError, match="exceeds"):
        apply_rope(x[:, :, :2], cos, sin, 31)


def test_cache_overflow_raises() -> None:
    model = tiny_model()
    cache = make_cache(model, max_len=4)
    with pytest.raises(ValueError, match="overflow"):
        model.forward_with_cache(torch.randint(0, 64, (1, 5)), cache)
    assert cache.seen == 0


def test_non_empty_prefill_raises() -> None:
    model = tiny_model()
    cache = make_cache(model)
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        model.forward_with_cache(ids[:, :4], cache)
    with pytest.raises(ValueError, match="empty cache"):
        model.forward_with_cache(ids[:, 4:], cache)


def test_unsupported_configuration_refuses_cache() -> None:
    model = tiny_model(n_loops=2)
    assert not model.supports_kv_cache()
    with pytest.raises(ValueError, match="not implemented"):
        model.forward_with_cache(
            torch.randint(0, 64, (1, 3)), make_cache(model)
        )


def test_cache_reports_its_size() -> None:
    model = tiny_model()
    cache = make_cache(model, max_len=8)
    cfg = model.cfg
    heads = cfg.n_kv_head or cfg.n_head
    per_element = 4  # float32
    expected = (
        2
        * cfg.n_layer
        * heads
        * (cfg.n_embd // cfg.n_head)
        * 8
        * per_element
    )
    assert cache.nbytes() == expected


class CharEncoding:
    """One byte per character, so a 256-token vocabulary covers the prompt."""

    def encode_ordinary(self, text: str) -> list[int]:
        return [ord(char) % 256 for char in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(token) for token in ids)

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return bytes([token_id])


def run_engine(
    engine: KaliaEngine, prompt: str, max_new: int = 6
) -> list[int]:
    sampled: list[int] = []
    original = engine._sample_next

    def wrapped(logits, generated, **kwargs):
        token = original(logits, generated, **kwargs)
        sampled.append(token)
        return token

    engine._sample_next = wrapped  # type: ignore[method-assign]
    list(
        engine.generate_events(
            prompt,
            max_new_tokens=max_new,
            temperature=0,
            top_k=0,
            top_p=1.0,
        )
    )
    return sampled


def test_engine_cache_matches_recompute() -> None:
    torch.manual_seed(0)
    model = GPT(
        GPTConfig(
            vocab_size=256,
            n_layer=2,
            n_head=4,
            n_embd=32,
            context_len=32,
            dropout=0.0,
            qk_norm=True,
            logit_softcap=30.0,
        )
    ).eval()
    encoding = CharEncoding()
    spec = DEFAULT_SPECS["kalia-v031"]
    plain = KaliaEngine(
        spec,
        model,
        encoding,
        torch.device("cpu"),
        max_new_tokens=8,
        chat_template="plain",
        use_kv_cache=False,
    )
    cached = KaliaEngine(
        spec,
        model,
        encoding,
        torch.device("cpu"),
        max_new_tokens=8,
        chat_template="plain",
        use_kv_cache=True,
    )

    assert cached.kv_cache_active
    assert run_engine(plain, "abc") == run_engine(cached, "abc")



def test_cached_engine_continues_after_context_fills() -> None:
    model = GPT(GPTConfig(vocab_size=256, n_layer=1, n_head=2,
                          n_embd=16, context_len=8)).eval()
    engines = [KaliaEngine(DEFAULT_SPECS["kalia-v031"], model, CharEncoding(),
                           torch.device("cpu"), max_new_tokens=4,
                           chat_template="plain", use_kv_cache=cache)
               for cache in (False, True)]
    completions = []
    for engine in engines:
        original_sample = engine._sample_next
        engine._sample_next = lambda *args, **kwargs: 65
        events = list(engine.generate_events("abcdefg", max_new_tokens=4, temperature=0))
        completions.append(events[-1]["completion_tokens"])
        engine._sample_next = original_sample
    assert completions == [4, 4]
    assert run_engine(engines[0], "abcdefg", 4) == run_engine(engines[1], "abcdefg", 4)


def test_generate_stops_at_optional_eos() -> None:
    model = tiny_model()
    eos = 3

    def forward(idx, *args, **kwargs):
        logits = torch.full((idx.size(0), idx.size(1), model.cfg.vocab_size), -100.0)
        logits[:, :, eos] = 100.0
        return logits, None

    model.forward = forward
    prompt = torch.tensor([[1, 2]])
    assert model.generate(prompt, max_new_tokens=4, top_k=1, eos_token_id=eos).tolist() == [[1, 2, eos]]
    assert model.generate(prompt, max_new_tokens=4, top_k=1).shape[1] == 6
