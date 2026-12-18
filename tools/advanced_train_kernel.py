"""Kaggle GPU: continue frozen X64 on Kalia-Advanced-v1 in resumable sessions."""
import time, json, hashlib, subprocess, sys, os, shutil
from pathlib import Path
import yaml
start = time.monotonic()
def log(*a): print(round(time.monotonic() - start, 1), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def find_match(root, name, digest):
    ps = []
    for p in root.rglob(name):
        try:
            if sha(p) == digest: ps.append(p)
        except OSError:
            pass
    assert ps, (name, digest)
    return ps[0]

ROOT = Path('/kaggle/working')
CODE = ROOT / 'code'
DATA_MANIFEST = json.loads((CODE / 'advanced_manifest.json').read_text())
files_meta = DATA_MANIFEST['files']
TRAIN_SHA = files_meta.get('train.bin') or files_meta['train_bin']
VAL_SHA = files_meta.get('val.bin') or files_meta['val_bin']
train_path = find_match(Path('/kaggle/input'), 'train.bin', TRAIN_SHA)
val_path = find_match(Path('/kaggle/input'), 'val.bin', VAL_SHA)
assert train_path.parent == val_path.parent
log('dataset verified', train_path.parent, DATA_MANIFEST['train_tokens'], DATA_MANIFEST['val_tokens'])

BASE_SHA = '29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3'
base_path = None
for p in Path('/kaggle/input').rglob('ckpt.pt'):
    if sha(p) == BASE_SHA: base_path = p; break
assert base_path is not None, 'X64 checkpoint missing'
resume_paths = sorted(Path('/kaggle/input').rglob('advanced_resume.pt'))
resume_src = resume_paths[0] if resume_paths else base_path
log('resume source', resume_src, sha(resume_src)[:16])

config = yaml.safe_load((CODE / 'config.yaml').read_text())
out = ROOT
cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
       str(CODE / 'train.py'), '--config', str(CODE / 'config.yaml'), '--resume-from', str(resume_src),
       '--data-dir', str(train_path.parent), '--out-dir', str(out), '--max-minutes', str(MAX_MINUTES)]
log('launch', ' '.join(cmd))
subprocess.run(cmd, cwd=str(CODE), check=True)
ckpt = out / 'ckpt.pt'
assert ckpt.exists()
resume_out = out / 'advanced_resume.pt'
ckpt.replace(resume_out)
report = dict(seconds=time.monotonic() - start, max_minutes=MAX_MINUTES, resume_source_sha=sha(resume_src),
              base_sha=BASE_SHA, train_sha=TRAIN_SHA, val_sha=VAL_SHA,
              final_checkpoint_sha=sha(resume_out), final_checkpoint_bytes=resume_out.stat().st_size,
              config=config)
for name in ['train_log.csv', 'val_log.csv']:
    p = out / name
    if p.exists():
        report[name] = p.read_text()
(out / 'session.json').write_text(json.dumps(report, indent=2, allow_nan=False))
log('complete', report['final_checkpoint_sha'][:16], report['final_checkpoint_bytes'])
