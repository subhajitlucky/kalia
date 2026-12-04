"""Kaggle CPU: real-model smoke test for the KALIA serving harness.

Loads v0.3.1 (58M) and the private X64 150M checkpoint on CPU, then drives the
actual FastAPI app with TestClient. No GPU quota, no training, no laptop model
run. The point is to prove that the server can load the real weights and answer
through both the raw and chat endpoints.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

COMMIT = "f0b2b13d5236cdf3bb2ac225beee57eda04885ed"
ROOT = Path("/kaggle/working/kalia")
OUT = Path("/kaggle/working/serve_smoke.json")


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def hf_token() -> str:
    for path in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(path):
            return path.read_text().strip()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF token unavailable")
    return token


def main() -> None:
    sh([sys.executable, "-m", "pip", "install", "-q", "fastapi>=0.115",
        "uvicorn>=0.30", "tiktoken>=0.7", "httpx"])

    if ROOT.exists():
        sh(["rm", "-rf", str(ROOT)])
    sh(["git", "init", str(ROOT)])
    sh(["git", "-C", str(ROOT), "remote", "add", "origin",
        "https://github.com/subhajitlucky/kalia.git"])
    sh(["git", "-C", str(ROOT), "fetch", "--depth", "1", "origin", COMMIT])
    sh(["git", "-C", str(ROOT), "checkout", "FETCH_HEAD"])
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    import torch
    from fastapi.testclient import TestClient

    from serve_kalia import DEFAULT_SPECS, KaliaEngine, Registry, create_app

    token = hf_token()
    os.environ["HF_TOKEN"] = token
    report: dict = {
        "experiment": "kalia-serve-smoke",
        "commit": COMMIT,
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "device": "cpu",
        "tests": {},
    }

    started = time.time()
    registry = Registry(
        [DEFAULT_SPECS["kalia-v031"], DEFAULT_SPECS["kalia-v150"]],
        device=torch.device("cpu"),
        dtype=torch.float32,
        hf_token=token,
        use_kv_cache=True,
    )
    registry.load_all()
    report["load_seconds"] = round(time.time() - started, 2)
    report["loaded"] = sorted(registry.engines)
    report["load_errors"] = registry.errors
    report["parameters"] = {
        model_id: engine.parameter_count
        for model_id, engine in registry.engines.items()
    }
    report["kv_cache_active"] = {
        model_id: engine.kv_cache_active
        for model_id, engine in registry.engines.items()
    }
    if "kalia-v031" not in registry.engines:
        OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        raise SystemExit("v0.3.1 did not load")

    client = TestClient(create_app(registry))

    health = client.get("/health")
    report["tests"]["health"] = {
        "status_code": health.status_code,
        "body": health.json(),
    }
    models = client.get("/v1/models")
    report["tests"]["models"] = {
        "status_code": models.status_code,
        "ids": [item["id"] for item in models.json()["data"]],
    }

    def post(path: str, payload: dict) -> tuple[int, dict, float]:
        t0 = time.time()
        response = client.post(path, json=payload)
        elapsed = time.time() - t0
        try:
            body = response.json()
        except Exception:
            body = {"text": response.text}
        return response.status_code, body, round(elapsed, 2)

    code, body, elapsed = post(
        "/v1/completions",
        {
            "model": "kalia-v031",
            "prompt": "Once upon a time",
            "max_tokens": 12,
            "temperature": 0,
            "top_k": 0,
        },
    )
    report["tests"]["completion_58m"] = {
        "status_code": code,
        "seconds": elapsed,
        "text": body.get("choices", [{}])[0].get("text", ""),
        "usage": body.get("usage"),
    }

    code, body, elapsed = post(
        "/v1/chat/completions",
        {
            "model": "kalia-v031",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 12,
            "temperature": 0,
            "top_k": 0,
        },
    )
    report["tests"]["chat_58m"] = {
        "status_code": code,
        "seconds": elapsed,
        "text": body.get("choices", [{}])[0].get("message", {}).get("content", ""),
        "usage": body.get("usage"),
    }

    t0 = time.time()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "kalia-v031",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 8,
            "temperature": 0,
            "top_k": 0,
            "stream": True,
        },
    ) as response:
        stream_text = "".join(response.iter_text())
    report["tests"]["chat_stream_58m"] = {
        "status_code": response.status_code,
        "seconds": round(time.time() - t0, 2),
        "has_done": "data: [DONE]" in stream_text,
        "chunks": stream_text.count("data: "),
    }

    t0 = time.time()
    with client.stream(
        "POST",
        "/api/generate",
        json={
            "model": "kalia-v031",
            "mode": "continue",
            "prompt": "Once upon a time",
            "max_new_tokens": 8,
            "temperature": 0,
            "top_k": 0,
            "stream": True,
        },
    ) as response:
        playground_text = "".join(response.iter_text())
    report["tests"]["playground_58m"] = {
        "status_code": response.status_code,
        "seconds": round(time.time() - t0, 2),
        "has_done": "data: [DONE]" in playground_text,
        "has_text": '"type": "text"' in playground_text,
    }

    if "kalia-v150" in registry.engines:
        code, body, elapsed = post(
            "/v1/completions",
            {
                "model": "kalia-v150",
                "prompt": "Once upon a time",
                "max_tokens": 8,
                "temperature": 0,
                "top_k": 0,
            },
        )
        report["tests"]["completion_150m"] = {
            "status_code": code,
            "seconds": elapsed,
            "text": body.get("choices", [{}])[0].get("text", ""),
            "usage": body.get("usage"),
        }
    else:
        report["tests"]["completion_150m"] = {
            "skipped": True,
            "error": registry.errors.get("kalia-v150"),
        }

    def greedy_text(engine: KaliaEngine, prompt: str, tokens: int = 8) -> str:
        events = list(
            engine.generate_events(
                prompt,
                max_new_tokens=tokens,
                temperature=0,
                top_k=0,
                top_p=1.0,
            )
        )
        return "".join(
            event["text"] for event in events if event["type"] == "text"
        )

    equivalence = {}
    for model_id, engine in registry.engines.items():
        plain = KaliaEngine(
            engine.spec,
            engine.model,
            engine.encoding,
            engine.device,
            max_new_tokens=engine.max_new_tokens,
            chat_template=engine.chat_template,
            use_kv_cache=False,
        )
        cached = KaliaEngine(
            engine.spec,
            engine.model,
            engine.encoding,
            engine.device,
            max_new_tokens=engine.max_new_tokens,
            chat_template=engine.chat_template,
            use_kv_cache=True,
        )
        plain_text = greedy_text(plain, "Once upon a time")
        cached_text = greedy_text(cached, "Once upon a time")
        equivalence[model_id] = {
            "match": plain_text == cached_text,
            "text": cached_text,
        }
    report["tests"]["cache_equivalence"] = equivalence

    report["ok"] = (
        report["tests"]["health"]["status_code"] == 200
        and report["tests"]["completion_58m"]["status_code"] == 200
        and report["tests"]["chat_58m"]["status_code"] == 200
        and report["tests"]["chat_stream_58m"]["has_done"]
        and report["tests"]["playground_58m"]["has_done"]
        and ("kalia-v150" in registry.engines)
        and all(report["kv_cache_active"].values())
        and all(item["match"] for item in equivalence.values())
    )
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["ok"]:
        raise SystemExit("serve smoke failed")


if __name__ == "__main__":
    main()
