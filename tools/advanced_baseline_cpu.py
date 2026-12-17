"""Kaggle CPU: fixed-window val and Phase 1 English baseline for frozen X64."""
from model import GPT, GPTConfig
import time, json, hashlib, math
start = time.monotonic()
def log(*a): print(round(time.monotonic() - start, 1), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def checked(name, h):
    for p in inp.rglob(name):
        if sha(p) == h: return p
    raise AssertionError((name, h))
out = Path('/kaggle/working')
assert not torch.cuda.is_available()
torch.set_num_threads(4)
torch.set_grad_enabled(False)
ckpt_path = checked('ckpt.pt', '29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3')
log('loading X64')
ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
cfg = GPTConfig(**ck['config']['model'])
net = GPT(cfg).eval()
net.load_state_dict(ck['model'], strict=True)
del ck
assert sum(p.numel() for p in net.parameters()) == 147803904
log('X64 loaded')
val = np.fromfile(checked('val.bin', DATA['files']['val.bin']), dtype='<u2')
assert DATA['files']['val.bin'] == '33f7b6a1f42a115fc96ea6cf5b09e961dde7fe038f7b21fcf683a1b6803fcac6'
starts = np.linspace(0, len(val) - 1025, 100, dtype=int)
assert len(set(starts.tolist())) == 100
def window_losses(starts_list):
    vals = []
    for j in range(0, len(starts_list), 4):
        batch = starts_list[j:j + 4]
        x = torch.stack([torch.from_numpy(val[s:s + 1024].astype(np.int64)) for s in batch])
        y = torch.stack([torch.from_numpy(val[s + 1:s + 1025].astype(np.int64)) for s in batch])
        logits = net(x)[0]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none').reshape(len(batch), -1).mean(1)
        vals.extend(loss.double().tolist())
        if j % 20 == 0: log('val windows', j + len(batch))
    return vals
vals = window_losses(starts.tolist())
log('val mean', float(np.mean(vals)))
eng_rows = [json.loads(l) for l in checked('private-english.jsonl', PHASE1['manifest']['english']).read_text().splitlines()]
assert len(eng_rows) == 500 and all(len(r['ids']) == 96 for r in eng_rows)
xeng = torch.tensor([[50256] + r['ids'] for r in eng_rows])
eng_losses = []
for j in range(0, 500, 8):
    x = xeng[j:j + 8, :-1]
    targets = xeng[j:j + 8, 1:]
    logits = net(x)[0]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction='none').reshape(len(x), -1).mean(1)
    eng_losses.extend(loss.double().tolist())
    if j % 80 == 0: log('english', j + len(x))
log('english mean', float(np.mean(eng_losses)))
report = dict(model='x64', model_sha='29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3',
              val_sha=DATA['files']['val.bin'], val_windows=[int(s) for s in starts],
              val_losses=vals, val_mean=float(np.mean(vals)), val_se=float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
              english_sha=PHASE1['manifest']['english'], english_losses=eng_losses,
              english_mean=float(np.mean(eng_losses)),
              english_se=float(np.std(eng_losses, ddof=1) / math.sqrt(len(eng_losses))),
              seconds=time.monotonic() - start)
(out / 'baseline.json').write_text(json.dumps(report, indent=2, allow_nan=False))
log('complete')
