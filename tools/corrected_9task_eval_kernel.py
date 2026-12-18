"""Kaggle GPU: corrected nine-task evaluation of v0.3.1, X64 and Advanced-v1."""
import os, sys, json, hashlib, subprocess, time, statistics
from pathlib import Path
start = time.monotonic()
out = Path('/kaggle/working')
code = out / 'code'
assert torch.cuda.is_available(), 'GPU required'
torch.set_num_threads(2)
def log(*a): print(round(time.monotonic() - start, 1), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def find(name, digest):
    for p in Path('/kaggle/input').rglob(name):
        if sha(p) == digest:
            return p
    raise AssertionError((name, digest))

CKPTS = {
    'v031': ('best_merged.pt', 'f59e059ce673d15601dc637940c713731fa77ca874202804395847ed9d415382'),
    'x64': ('ckpt.pt', '29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3'),
    'advanced': ('advanced_resume.pt', '64d2efe53d36fc035d0e2d09c16a75b7e6c1376dc5ef2252d0c2da4d47b0b73d'),
}
found = {label: find(name, digest) for label, (name, digest) in CKPTS.items()}
log('checkpoints', {k: str(v) for k, v in found.items()})
for k, v in found.items():
    log('ckpt sha', k, sha(v), v.stat().st_size)

log('installing lm-eval')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'lm-eval==0.4.9', 'transformers<5', 'datasets', 'tiktoken', 'pyyaml'], check=True)
import importlib.metadata as md
versions = {}
for pkg in ['lm-eval', 'lm_eval', 'transformers', 'torch', 'datasets', 'tiktoken']:
    try: versions[pkg] = md.version(pkg)
    except Exception: pass
log('versions', versions)

TASKS = 'arc_easy,arc_challenge,boolq,hellaswag,lambada_openai,openbookqa,piqa,sciq,winogrande'
TASK_LIST = TASKS.split(',')
LIMIT = 2000
raw = {}
for label in ['v031', 'x64', 'advanced']:
    out_json = out / f'bench_{label}.json'
    log('starting', label)
    t0 = time.monotonic()
    subprocess.run([sys.executable, str(code / 'eval_bench.py'),
                    '--ckpt', str(found[label]), '--tasks', TASKS,
                    '--limit', str(LIMIT), '--device', 'cuda', '--out', str(out_json)],
                   cwd=str(code), check=True)
    raw[label] = json.loads(out_json.read_text())
    log('finished', label, round(time.monotonic() - t0, 1), 's')

def get_metric(label, task, key='acc,none'):
    return float(raw[label][task][key])
summary = {}
for label in ['v031', 'x64', 'advanced']:
    tasks = {}
    for task in TASK_LIST:
        row = raw[label][task]
        tasks[task] = {k: row[k] for k in row if isinstance(row[k], (int, float))}
    accs = [get_metric(label, t, 'acc,none') for t in TASK_LIST]
    summary[label] = dict(per_task=tasks, mean_acc=sum(accs) / len(accs),
                          cheatsheet=raw[label])
deltas = {}
for a, b in [('v031', 'x64'), ('x64', 'advanced'), ('v031', 'advanced')]:
    per = {}
    for t in TASK_LIST:
        va = get_metric(a, t); vb = get_metric(b, t)
        per[t] = dict(a=va, b=vb, delta_pp=(vb - va) * 100.0)
    deltas[f'{b}_minus_{a}'] = dict(
        mean_a=summary[a]['mean_acc'], mean_b=summary[b]['mean_acc'],
        mean_delta_pp=(summary[b]['mean_acc'] - summary[a]['mean_acc']) * 100.0,
        per_task=per)
report = dict(
    experiment='corrected-9task-v2', tasks=TASK_LIST, limit=LIMIT,
    tokenization='joint-context-continuation-v2', scoring='windowed-all-targets-v1',
    packages=versions,
    checkpoints={k: dict(path=str(v), sha256=sha(v), bytes=v.stat().st_size) for k, v in found.items()},
    code_hashes={f: sha(code / f) for f in ['eval_bench.py', 'kalia_lm.py', 'model.py', 'data.py', 'eval_reversibility.py']},
    summary=summary, deltas=deltas, seconds=time.monotonic() - start,
    note='Same session, same lm-eval and same cached datasets for all three checkpoints; upstream lm-eval dataset revisions are not explicitly pinned.')
(out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
log('complete', {k: round(v['mean_acc'], 4) for k, v in summary.items()})
