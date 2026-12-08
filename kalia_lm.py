"""lm-evaluation-harness adapter for KALIA checkpoints (CPU-friendly).

Usage (inside a Kaggle CPU kernel):

    import lm_eval
    from kalia_lm import KaliaLM
    model = KaliaLM(ckpt="/kaggle/input/.../ckpt.pt", device="cpu")
    results = lm_eval.simple_evaluate(model=model, tasks=["piqa"], limit=500)

Implements the three LM primitives the harness needs: loglikelihood,
loglikelihood_rolling, and a minimal greedy generate_until. No transformers
dependency: the model definition and tokenizer are the project's own.
"""

from __future__ import annotations

import torch
from lm_eval.api.model import LM

from eval_reversibility import load_model


class TokenizerAdapter:
    """GPT-2 tiktoken or a KALIA K-Tok tokenizer file.

    The eval harness only needs ``encode_ordinary`` and ``decode``; this keeps
    the existing GPT-2 path byte-identical and lets a K-Tok model use its own
    vocabulary without changing the harness.
    """

    def __init__(self, tokenizer_path: str | None = None):
        if tokenizer_path:
            from tokenizers import Tokenizer

            self._tok = Tokenizer.from_file(str(tokenizer_path))
            self._kind = "ktok"
            self.eot_token_id = self._tok.token_to_id("<|endoftext|>") or 0
        else:
            import tiktoken

            self._enc = tiktoken.get_encoding("gpt2")
            self._kind = "gpt2"
            self.eot_token_id = 50256

    def encode_ordinary(self, text: str) -> list[int]:
        if self._kind == "ktok":
            return self._tok.encode(text, add_special_tokens=False).ids
        return self._enc.encode_ordinary(text)

    def decode(self, ids, **kwargs) -> str:
        if self._kind == "ktok":
            return self._tok.decode(list(ids), skip_special_tokens=False)
        return self._enc.decode(list(ids))


class KaliaLM(LM):
    def __init__(self, ckpt: str, device: str = "cpu", batch_size: int = 1,
                 tokenizer_path: str | None = None):
        super().__init__()
        self._device = torch.device(device)
        self._batch_size = batch_size
        self.model = load_model(ckpt, self._device)
        self.enc = TokenizerAdapter(tokenizer_path)
        self._max_length = int(self.model.cfg.context_len)

    # ---- harness interface -------------------------------------------------
    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def eot_token_id(self) -> int:
        return self.enc.eot_token_id

    def tok_encode(self, string: str, **kwargs) -> list[int]:
        return self.enc.encode_ordinary(string)

    def tok_decode(self, tokens, **kwargs) -> str:
        return self.enc.decode(list(tokens))

    # ---- internals ---------------------------------------------------------
    def _logits(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor(ids, dtype=torch.long, device=self._device).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)[0]
        return logits[0]

    @staticmethod
    def _args(request):
        return request.args if hasattr(request, "args") else tuple(request)

    def _score_tokens(self, context, targets):
        """Score disjoint target spans, carrying prior tokens into each window."""
        context = context[-self.max_length:] or [self.eot_token_id]
        ids = context + targets
        start = len(context)
        total = 0.0
        greedy = True
        while start < len(ids):
            # Fill the first window, then overlap by at least half a window.
            capacity = (self.max_length - len(context) + 1 if start == len(context)
                        else max(1, self.max_length // 2))
            end = min(len(ids), start + capacity)
            inputs = ids[max(0, end - 1 - self.max_length):end - 1]
            logits = self._logits(inputs)[-(end - start):]
            labels = torch.tensor(ids[start:end], device=logits.device)
            logp = torch.log_softmax(logits, dim=-1)
            total += float(logp.gather(1, labels[:, None]).sum())
            greedy = greedy and bool((logits.argmax(dim=-1) == labels).all())
            start = end
        return total, greedy

    # ---- primitives --------------------------------------------------------
    def loglikelihood(self, requests):
        results = []
        for request in requests:
            context, continuation = self._args(request)
            if not continuation:
                results.append((0.0, True))
                continue
            context_tokens = self.tok_encode(context)
            combined_tokens = self.tok_encode(context + continuation)
            boundary = 0
            for context_token, combined_token in zip(context_tokens, combined_tokens):
                if context_token != combined_token:
                    break
                boundary += 1
            results.append(self._score_tokens(combined_tokens[:boundary], combined_tokens[boundary:]))
        return results

    def loglikelihood_rolling(self, requests):
        results = []
        for request in requests:
            (text,) = self._args(request)
            score, _ = self._score_tokens([], self.tok_encode(text))
            results.append(score)
        return results

    def generate_until(self, requests):
        results = []
        for request in requests:
            context, gen_kwargs = self._args(request)
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            max_gen = int(gen_kwargs.get("max_gen_toks", 64))
            ids = self.tok_encode(context)[-self.max_length :]
            generated: list[int] = []
            for _ in range(max_gen):
                logits = self._logits((ids + generated)[-self.max_length :])
                generated.append(int(logits[-1].argmax()))
                text = self.tok_decode(generated)
                if any(stop and stop in text for stop in until):
                    break
            results.append(self.tok_decode(generated))
        return results
