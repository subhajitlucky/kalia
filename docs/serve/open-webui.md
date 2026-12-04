# Open WebUI with KALIA

Open WebUI is a polished browser chat interface. It does not contain a model.
It connects to an OpenAI-compatible server. We run that server ourselves with
`serve_kalia.py`.

The result is: **our weights + our server + a familiar UI.** The model is still
a 58M/150M base model, so read the honesty note at the bottom before judging the
answers.

## 1. Start KALIA

On the host machine:

```bash
cd kalia
. .venv/bin/activate
pip install -r requirements-serve.txt

# If Open WebUI runs in Docker, the server must listen on an interface the
# container can reach. 127.0.0.1 is not reachable from a Docker bridge.
python serve_kalia.py \
  --models kalia-v031 \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key local-kalia
```

Check it:

```bash
curl http://127.0.0.1:8000/health
curl -H 'Authorization: Bearer local-kalia' http://127.0.0.1:8000/v1/models
```

`--host 0.0.0.0` exposes the server to your local network. The API key is not
optional in that case. Do not port-forward it to the public internet.

If you only use the browser playground on the same machine, keep the default
`--host 127.0.0.1` and no API key.

## 2. Start Open WebUI

### Docker Desktop (macOS / Windows)

```bash
docker run -d \
  --name open-webui \
  -p 3000:8080 \
  --add-host=host.docker.internal:host-gateway \
  -e OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 \
  -e OPENAI_API_KEY=local-kalia \
  -v open-webui:/app/backend/data \
  --restart unless-stopped \
  ghcr.io/open-webui/open-webui:main
```

### Linux

```bash
docker run -d \
  --name open-webui \
  -p 3000:8080 \
  --add-host=host.docker.internal:host-gateway \
  -e OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 \
  -e OPENAI_API_KEY=local-kalia \
  -v open-webui:/app/backend/data \
  --restart unless-stopped \
  ghcr.io/open-webui/open-webui:main
```

If `host.docker.internal` does not resolve on your Docker version, use host
networking instead (Linux only):

```bash
docker run -d \
  --name open-webui \
  --network host \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
  -e OPENAI_API_KEY=local-kalia \
  -v open-webui:/app/backend/data \
  --restart unless-stopped \
  ghcr.io/open-webui/open-webui:main
```

With `--network host`, Open WebUI listens on **8080**, not 3000:
<http://127.0.0.1:8080/>.

Open <http://127.0.0.1:3000/> and create the first account. It is local; the
account stays in the `open-webui` Docker volume.

## 3. Connect the model

The environment variables above usually create the connection automatically.
If the model does not appear:

1. Open **Admin Panel → Settings → Connections**.
2. Under **OpenAI API**, set:
   - **Base URL:** `http://host.docker.internal:8000/v1`
   - **API Key:** `local-kalia` (or the key you passed to `--api-key`)
3. Click **Save**, then the refresh icon next to the connection.
4. Start a new chat and choose **KALIA v0.3.1 (58M)** from the model menu.

If you loaded the 150M too, it appears as **KALIA X64 (150M research)**.

## 4. What to type

Use it as a **text continuer**:

```text
Once upon a time, in a village by the river,
```

Use the **chat** shape only as an experiment:

```text
Hello
```

For the base checkpoints, the server treats that as a plain continuation:
`Hello\n` goes in, and the model continues it. If you started the server with
`--adapter docs/results/x56-chat-v0/chat_lora.pt`, the server instead wraps it
as:

```text
User: Hello
Assistant: 
```

X56 showed that the 58M base can learn the surface format but not arithmetic,
word manipulation, context QA, or held-out instructions. Open WebUI's polished
frame does not change that.

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `Connection refused` in Open WebUI | server bound to `127.0.0.1`; Docker cannot reach it | start with `--host 0.0.0.0`, keep the API key |
| `401 Invalid API key` | key mismatch | use the same `--api-key` value in Open WebUI |
| model list is empty | no model loaded | check `curl http://127.0.0.1:8000/health`; for the 150M, check `HF_TOKEN` |
| first token takes seconds | CPU inference, no KV cache | use a GPU or keep generations short |
| streaming hangs | a proxy is buffering SSE | connect directly; the server sends `X-Accel-Buffering: no` |
| answers ignore the question | it is a base model | use `Continue text`, not chat |

## Security

- The server has no user accounts. The API key is one shared bearer token.
- `--host 0.0.0.0` exposes it to every device on your network. Use a firewall
  and a key.
- Do not expose it to the public internet without a reverse proxy, TLS, and a
  real auth layer.
- The 150M checkpoint is private. Do not put `HF_TOKEN` in a browser or in a
  public notebook.

## Honesty note

This is a **serving harness**, not a capability release. It does not fine-tune,
distill, retrieve, or call a bigger model. The public base remains v0.3.1. The
150M research base remains unpromoted because its 9-task mean (0.4435) missed
the 0.468 gate.
