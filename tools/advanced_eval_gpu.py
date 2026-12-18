"""Kaggle GPU: evaluate X64 vs Advanced-v1 candidate on fixed val, English and Phase 3/4 suites."""
import numpy as np, torch, tiktoken, math, random, hashlib, json, time
from model import GPT, GPTConfig
from kv_cache import KVCache
from collections import defaultdict
start = time.monotonic()
out = Path('/kaggle/working')
assert torch.cuda.is_available()
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = 'cuda:0'
def log(*a): print(round(time.monotonic() - start, 1), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def checked(name, h):
    for p in inp.rglob(name):
        if sha(p) == h: return p
    raise AssertionError((name, h))
def read(p):
    with p.open() as f: return list(map(json.loads, f))
log('loading X64')
x64_path = checked('ckpt.pt', '29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3')
cand_paths = [p for p in inp.rglob('advanced_resume.pt')]
assert len(cand_paths) == 1, cand_paths
cand_path = cand_paths[0]
log('candidate', cand_path, sha(cand_path)[:16])
ck_base = torch.load(x64_path, map_location='cpu', weights_only=False)
ck_cand = torch.load(cand_path, map_location='cpu', weights_only=False)
assert ck_cand['step'] == 5800 and ck_cand['tokens'] == 3040870400, (ck_cand['step'], ck_cand['tokens'])
assert ck_base['config']['model'] == ck_cand['config']['model']
cfg = ck_base['config']
x64_state = ck_base['model']
cand_state = ck_cand['model']
del ck_base, ck_cand
net = GPT(GPTConfig(**cfg['model'])).to(dev).eval()
assert sum(p.numel() for p in net.parameters()) == 147803904
assert net.supports_kv_cache()
enc = tiktoken.get_encoding('gpt2')
token = enc.encode_ordinary
stop_ids = {50256} | set(token('\n'))
def load_state(state):
    net.load_state_dict(state, strict=True)
    net.eval()
def norm_answer(s):
    s = s.split('\n', 1)[0].strip()
    if s.endswith('.'): s = s[:-1].rstrip()
    return ' '.join(s.casefold().split())

# Fixed val windows.
val = np.fromfile(checked('val.bin', DATA['files']['val.bin']), dtype='<u2')
assert DATA['files']['val.bin'] == BASELINE['val_sha']
starts = BASELINE['val_windows']
assert len(starts) == 100 and all(starts[i] < starts[i + 1] for i in range(99))
@torch.no_grad()
def val_losses():
    net.eval(); vals = []
    for j in range(0, 100, 4):
        batch = starts[j:j + 4]
        x = torch.stack([torch.from_numpy(val[s:s + 1024].astype(np.int64)) for s in batch]).to(dev)
        y = torch.stack([torch.from_numpy(val[s + 1:s + 1025].astype(np.int64)) for s in batch]).to(dev)
        logits = net(x)[0]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none').reshape(len(batch), -1).mean(1)
        vals.extend(loss.double().cpu().tolist())
    return vals
# Phase 1 English retention.
eng_rows = read(checked('private-english.jsonl', PHASE1['manifest']['english']))
assert len(eng_rows) == 500 and all(len(r['ids']) == 96 for r in eng_rows)
xeng = torch.tensor([[50256] + r['ids'] for r in eng_rows], device=dev)
@torch.no_grad()
def english_losses():
    net.eval(); vals = []
    for j in range(0, 500, 8):
        x = xeng[j:j + 8, :-1]; y = xeng[j:j + 8, 1:]
        logits = net(x)[0]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none').reshape(len(x), -1).mean(1)
        vals.extend(loss.double().cpu().tolist())
    return vals

@torch.no_grad()
def score_suite(manifest, label):
    conf_q = read(checked('questions.jsonl', manifest['files']['questions.jsonl']))
    conf_e = read(checked('english.jsonl', manifest['files']['english.jsonl']))
    assert len(conf_q) == 384 and len(conf_e) == 500
    eng = torch.tensor([[50256] + r['ids'] for r in conf_e], device=dev)
    net.eval()
    eng_l = []
    for j in range(0, 500, 12):
        x = eng[j:j + 12, :-1]; y = eng[j:j + 12, 1:]
        logits = net(x)[0]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none').reshape(len(x), -1).mean(1)
        eng_l.extend(loss.double().cpu().tolist())
    conf_rows = []
    for r in conf_q:
        pids = token(r['prompt']); tids = token(' ' + r['answer'])
        assert token(r['prompt'] + ' ' + r['answer']) == pids + tids
        conf_rows.append((r, pids, tids))
    groups = defaultdict(list)
    for i, (r, pids, tids) in enumerate(conf_rows): groups[len(pids)].append((i, pids))
    generated = {}
    for L, items in sorted(groups.items()):
        for j in range(0, len(items), 32):
            batch = items[j:j + 32]; n = len(batch)
            cache = KVCache(cfg['model']['n_layer'], n, cfg['model'].get('n_kv_head') or cfg['model']['n_head'],
                            cfg['model']['n_embd'] // cfg['model']['n_head'], L + 48, device=dev)
            x = torch.tensor([p for _, p in batch], dtype=torch.long, device=dev)
            logits = net.forward_with_cache(x, cache)[:, -1]
            outs = [[] for _ in range(n)]; done = [False] * n
            for step_i in range(48):
                nxt = logits.argmax(-1)
                for b, tid in enumerate(nxt.tolist()):
                    if not done[b]:
                        if tid in stop_ids: done[b] = True
                        else: outs[b].append(int(tid))
                if all(done) or step_i == 47: break
                logits = net.forward_with_cache(nxt[:, None], cache)[:, -1]
            for b, (i, _) in enumerate(batch):
                generated[i] = enc.decode(outs[b], errors='replace')
    order = sorted(range(384), key=lambda i: len(conf_rows[i][1]) + len(conf_rows[i][2]))
    answer_nll = {}
    for j in range(0, 384, 4):
        batch = order[j:j + 4]
        seqs = [conf_rows[i][1] + conf_rows[i][2] for i in batch]
        maxlen = max(map(len, seqs))
        x = torch.zeros((len(batch), maxlen), dtype=torch.long, device=dev)
        for b, seq in enumerate(seqs): x[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        logits = net(x)[0]
        assert torch.isfinite(logits).all()
        for b, i in enumerate(batch):
            _, pids, tids = conf_rows[i]
            p = len(pids); n = len(tids)
            pred = logits[b, p - 1:p + n - 1].float().log_softmax(-1)
            tgt = torch.tensor(tids, dtype=torch.long, device=dev)
            answer_nll[i] = float((-pred.gather(1, tgt[:, None]).squeeze(1)).sum().item() / n)
    items = []
    for i, (r, pids, tids) in enumerate(conf_rows):
        text = generated[i]; nt = norm_answer(text)
        items.append(dict(id=r['id'], stream=r['stream'], pair_id=r['pair_id'], position=r['position'],
                          method=r['method'], generated=text, generated_norm=nt,
                          correct=int(nt == norm_answer(r['answer'])), nll=answer_nll[i]))
    def sm(rows):
        return dict(n=len(rows), correct=sum(x['correct'] for x in rows),
                    accuracy=sum(x['correct'] for x in rows) / len(rows),
                    answer_nll=float(np.mean([x['nll'] for x in rows])))
    per = {k: sm([x for x in items if x['stream'] == k]) for k in 'ABCDEFGH'}
    flip = both = 0
    for i in range(0, 384, 2):
        a, b = items[i], items[i + 1]
        if a['generated_norm'] != b['generated_norm']: flip += 1
        if a['correct'] and b['correct']: both += 1
    total = sm(items)
    total.update(per_stream=per, pair_flip=flip / 192, pair_flip_count=flip,
                 pair_both_correct=both, pair_both_count=both,
                 empty_count=sum(x['generated_norm'] == '' for x in items),
                 empty_rate=sum(x['generated_norm'] == '' for x in items) / 384,
                 english_mean=float(np.mean(eng_l)))
    return total, items, eng_l

# X64 baseline computed directly for exact comparison.
load_state(x64_state)
base_val = val_losses()
base_eng = english_losses()
assert abs(np.mean(base_val) - BASELINE['val_mean']) < 1e-4, (np.mean(base_val), BASELINE['val_mean'])
assert abs(np.mean(base_eng) - BASELINE['english_mean']) < 1e-4
base_suites = {}
for name, man in [('phase3', CONFIRM3), ('phase4', CONFIRM4)]:
    s, items, eng_l = score_suite(man, 'x64')
    base_suites[name] = (s, items, eng_l)
    log('x64', name, s['correct'], round(s['accuracy'], 4), round(s['answer_nll'], 4), 'empty', s['empty_count'], 'flip', s['pair_flip_count'])
# Candidate.
load_state(cand_state)
cand_val = val_losses()
cand_eng = english_losses()
cand_suites = {}
for name, man in [('phase3', CONFIRM3), ('phase4', CONFIRM4)]:
    s, items, eng_l = score_suite(man, 'cand')
    cand_suites[name] = (s, items, eng_l)
    log('candidate', name, s['correct'], round(s['accuracy'], 4), round(s['answer_nll'], 4), 'empty', s['empty_count'], 'flip', s['pair_flip_count'])

def paired_bootstrap(base, cand, seed):
    b = np.asarray(base, dtype=float); c = np.asarray(cand, dtype=float)
    diff = b - c  # positive means candidate better (lower loss)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    draws = diff[idx].mean(1)
    return dict(base_mean=float(b.mean()), candidate_mean=float(c.mean()), improvement=float(diff.mean()),
                ci95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))])
val_cmp = paired_bootstrap(base_val, cand_val, 7101)
eng_cmp = paired_bootstrap(base_eng, cand_eng, 7102)
suites = {}
for name in ['phase3', 'phase4']:
    bs, bi, be = base_suites[name]; cs, ci, ce = cand_suites[name]
    acc_pairs_b = np.array([x['correct'] for x in bi], dtype=float).reshape(192, 2).mean(1)
    acc_pairs_c = np.array([x['correct'] for x in ci], dtype=float).reshape(192, 2).mean(1)
    nll_pairs_b = np.array([x['nll'] for x in bi], dtype=float).reshape(192, 2).mean(1)
    nll_pairs_c = np.array([x['nll'] for x in ci], dtype=float).reshape(192, 2).mean(1)
    rng = np.random.default_rng(7103)
    idx = rng.integers(0, 192, size=(10000, 192))
    acc_samples = (acc_pairs_c - acc_pairs_b)[idx].mean(1)
    nll_samples = (nll_pairs_b - nll_pairs_c)[idx].mean(1)
    suites[name] = dict(x64=bs, candidate=cs,
                        accuracy_diff=float(cs['accuracy'] - bs['accuracy']),
                        accuracy_ci95=[float(np.percentile(acc_samples, 2.5)), float(np.percentile(acc_samples, 97.5))],
                        nll_improvement=float(bs['answer_nll'] - cs['answer_nll']),
                        nll_ci95=[float(np.percentile(nll_samples, 2.5)), float(np.percentile(nll_samples, 97.5))],
                        flip_delta=float(cs['pair_flip'] - bs['pair_flip']),
                        empty_delta=cs['empty_count'] - bs['empty_count'],
                        english_delta=float(cs['english_mean'] - bs['english_mean']))
report = dict(x64_sha='29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3',
              candidate_sha=sha(cand_path), candidate_bytes=cand_path.stat().st_size,
              val=val_cmp, english=eng_cmp,
              english_guard_ok=bool(eng_cmp['candidate_mean'] - eng_cmp['base_mean'] <= .03),
              val_improved=bool(val_cmp['improvement'] > 0),
              suites=suites, seconds=time.monotonic() - start)
(out / 'eval.json').write_text(json.dumps(report, indent=2, allow_nan=False))
log('complete val', val_cmp['base_mean'], val_cmp['candidate_mean'], val_cmp['improvement'], val_cmp['ci95'],
    'english_delta', eng_cmp['candidate_mean'] - eng_cmp['base_mean'])
