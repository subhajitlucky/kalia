"""Kaggle CPU: build Kalia-Advanced-v2 = 60% Advanced-v1 + 40% X64 replay."""
import json, hashlib, time
from pathlib import Path
start = time.monotonic()
out = Path('/kaggle/working')
def log(*a): print(round(time.monotonic() - start, 1), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def checked(name, h):
    for p in inp.rglob(name):
        if sha(p) == h: return p
    raise AssertionError((name, h))
ADV = ADV_MANIFEST
adv_train_p = checked('train.bin', ADV['files']['train.bin'])
adv_val_p = checked('val.bin', ADV['files']['val.bin'])
v2b_train = [p for p in inp.rglob('train.bin') if 'kalia-prep-v2b' in str(p)]
v2b_val = [p for p in inp.rglob('val.bin') if 'kalia-prep-v2b' in str(p)]
assert len(v2b_train) == 1 and len(v2b_val) == 1, (v2b_train, v2b_val)
v2b_train_p, v2b_val_p = v2b_train[0], v2b_val[0]
adv_t = np.memmap(adv_train_p, dtype='<u2', mode='r')
adv_v = np.memmap(adv_val_p, dtype='<u2', mode='r')
v2b_t = np.memmap(v2b_train_p, dtype='<u2', mode='r')
v2b_v = np.memmap(v2b_val_p, dtype='<u2', mode='r')
log('sources', len(adv_t), len(v2b_t), len(v2b_v))
fine = int(ADV['counts']['fineweb'])
assert len(adv_t) >= fine + 60_000_000
TARGET_ADV = 300_000_000
ADV_FINE = 250_000_000
ADV_VER = TARGET_ADV - ADV_FINE
TARGET_REPLAY = 200_000_000
out_t = (out / 'train.bin').open('wb')
def copy_span(mem, start, n, fh):
    end = min(len(mem), start + n)
    tail = np.asarray(mem[max(start, end - 2048):end])
    idx = np.flatnonzero(tail == 50256)
    if len(idx): end = max(start, end - 2048) + int(idx[-1]) + 1
    arr = np.asarray(mem[start:end])
    arr.tofile(fh)
    return len(arr)
written_adv_fine = copy_span(adv_t, 0, ADV_FINE, out_t)
written_adv_ver = copy_span(adv_t, fine, ADV_VER, out_t)
adv_written = written_adv_fine + written_adv_ver
# Deterministic evenly spaced replay chunks across the old X64 corpus.
n_chunks = 200
chunk = TARGET_REPLAY // n_chunks
starts = np.linspace(0, len(v2b_t) - chunk, n_chunks, dtype=int)
replay_written = 0
for s in starts:
    arr = np.asarray(v2b_t[int(s):int(s) + chunk])
    arr.tofile(out_t)
    replay_written += len(arr)
out_t.close()
out_v = (out / 'val.bin').open('wb')
v_adv = copy_span(adv_v, 0, 1_500_000, out_v)
v_rep = copy_span(v2b_v, 0, 1_500_000, out_v)
out_v.close()
log('written', written_adv_fine, written_adv_ver, replay_written, v_adv, v_rep)
manifest = dict(
    dataset='kalia-advanced-v2', tokenizer='gpt2',
    mix=dict(advanced_fineweb=written_adv_fine, advanced_verified=written_adv_ver,
             replay_v2b=replay_written, replay_chunks=n_chunks,
             advanced_share=adv_written / (adv_written + replay_written),
             replay_share=replay_written / (adv_written + replay_written)),
    train_tokens=written_adv_fine + written_adv_ver + replay_written,
    val_tokens=v_adv + v_rep,
    sources=dict(advanced_v1_manifest_sha=sha(Path('/kaggle/working/advanced_v1_manifest.json')) if Path('/kaggle/working/advanced_v1_manifest.json').exists() else None,
                 advanced_train=ADV['files']['train.bin'], advanced_val=ADV['files']['val.bin'],
                 v2b_train=sha(v2b_train_p), v2b_val=sha(v2b_val_p), v2b_train_tokens=len(v2b_t), v2b_val_tokens=len(v2b_v)),
    files=dict(train_bin=sha(out / 'train.bin'), val_bin=sha(out / 'val.bin')),
    seconds=time.monotonic() - start)
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True))
log('complete', manifest['train_tokens'], manifest['val_tokens'])
