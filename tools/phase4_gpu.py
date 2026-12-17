"""Kaggle only, private Phase 4 direct-answer confirmation comparison. No upload."""
import numpy as np, torch, tiktoken, random, gc, math
from model import GPT, GPTConfig
from kv_cache import KVCache
import phase1c_ac, phase1c_bh, phase1c_de, phase1c_fg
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
    ps = []
    for p in inp.rglob(name):
        if sha(p) == h: ps.append(p)
    assert len(ps) == 1, (name, len(ps))
    return ps[0]
def read(p):
    with p.open() as f: yield from map(json.loads, f)
def rawsha(a): return hashlib.sha256(a.tobytes()).hexdigest()
def digest(s): return hashlib.blake2b(s.encode(), digest_size=16).digest()
def norm(s): return ' '.join(s.casefold().split())
enc = tiktoken.get_encoding('gpt2')
token = enc.encode_ordinary
manifest = BASE['manifest']
log('GPU', torch.cuda.get_device_name(), torch.cuda.device_count())
parent = checked('out/ckpt.pt', manifest['checkpoint'])
pilot = np.fromfile(checked('pilot.bin', PILOT['files']['pilot.bin']), dtype='<u2')
assert len(pilot) == 1642565 + 6203
idx = list(read(checked('index.jsonl', PILOT['files']['index.jsonl'])))
assert sum(r['length'] + 1 for r in idx) == len(pilot)
# Plain pilot stream exactly as Phase 2; fixed direct-answer masked replacement.
rng = random.Random(62201)
common = []; quota = 0
for r in idx:
    s = r['offset']; n = r['length'] + 1
    assert pilot[s + n - 1] == 50256
    if r['source'] in 'DEFGI' and quota < len(pilot) // 4 and rng.random() < .55:
        quota += n
    else:
        common.append(pilot[s:s + n])
assert quota >= len(pilot) // 5 and quota == 412377, quota
assert rawsha(pilot) == '757899e3ab466250ec4a299a011c33aa72162051acd4f4be998dded769e92f8b'
held = []
for k in 'ABCDEFGH':
    val = np.fromfile(checked(k + '-dev.bin', CUR['files'][k + '-dev.bin']), dtype='<u2')
    assert len(val) >= 4097
    held.append(val[:4097])
mods = dict(A=phase1c_ac, B=phase1c_bh, C=phase1c_ac, D=phase1c_de,
            E=phase1c_de, F=phase1c_fg, G=phase1c_fg, H=phase1c_bh)
extra = []; extra_counts = {}
for k, w in zip('ABCDEFGH', [12, 10, 32, 10, 10, 10, 8, 8]):
    need = math.ceil(quota * w / 100)
    acc = 0; nrec = 0
    for row in read(checked(k + '-train.jsonl', CUR['files'][k + '-train.jsonl'])):
        seed, m, offset, length, qh, h, style, ns = row
        item = mods[k].generate(k, random.Random(seed))
        assert item is not None, (k, seed)
        method, key, q, steps, y = item
        answer = str(y)
        assert method == m and digest(norm(q)).hex() == qh, (k, seed)
        prompt_text = f'Question: {q}\nAnswer:'
        pids = token(prompt_text); aids = token(' ' + answer)
        assert token(prompt_text + ' ' + answer) == pids + aids
        assert len(pids) > 0 and len(aids) > 0 and len(pids) + len(aids) + 1 <= 1000
        assert 50256 not in pids and 50256 not in aids
        seq = np.asarray(pids + aids + [50256], dtype=np.uint16)
        msk = np.r_[np.zeros(len(pids), dtype=bool), np.ones(len(aids) + 1, dtype=bool)]
        extra.append((seq, msk))
        acc += len(seq); nrec += 1
        if acc >= need: break
    assert acc >= need, (k, acc, need)
    extra_counts[k] = dict(records=nrec, tokens=acc, need=need)
    log('fixed extra', k, nrec, acc, need)
rng.shuffle(extra)
combined = [(seg, np.ones(len(seg), dtype=bool)) for seg in common]
for seg, msk in extra:
    combined.insert(rng.randrange(len(combined) + 1), (seg, msk))
fixed_stream = np.concatenate([seg for seg, msk in combined])[:len(pilot)]
fixed_mask = np.concatenate([msk for seg, msk in combined])[:len(pilot)]
assert len(fixed_stream) == len(fixed_mask) == len(pilot)
assert fixed_mask.sum() > 0 and not np.all(fixed_mask)
log('training streams verified', len(pilot), quota, 'fixed masks', int(fixed_mask.sum()), 'extra records', len(extra))
del combined, extra, common

# Fresh confirmation files.
conf_q = list(read(checked('questions.jsonl', CONFIRM['files']['questions.jsonl'])))
conf_e = list(read(checked('english.jsonl', CONFIRM['files']['english.jsonl'])))
assert len(conf_q) == 384 and len(conf_e) == 500
assert CONFIRM['counts']['pairs'] == 192 and CONFIRM['counts']['english_targets'] == 48000
assert [r['id'] for r in conf_q] == list(range(384))
for i in range(0, 384, 2):
    a, b = conf_q[i], conf_q[i + 1]
    assert a['pair_id'] == b['pair_id'] and a['stream'] == b['stream'] and a['method'] == b['method']
    assert a['position'] == 0 and b['position'] == 1
    assert ' '.join(a['answer'].casefold().split()) != ' '.join(b['answer'].casefold().split())
log('confirmation manifest verified', len(conf_q), len(conf_e))

evaldata = torch.tensor(np.array(held).astype('int64'), device=dev)
english = torch.tensor([[50256] + r['ids'] for r in conf_e], device=dev)
assert english.shape == (500, 97)
stop_ids = {50256} | set(token('\n'))
conf_rows = []
for r in conf_q:
    pids = token(r['prompt']); tids = token(' ' + r['answer'])
    assert token(r['prompt'] + ' ' + r['answer']) == pids + tids, r['id']
    assert len(pids) + len(tids) <= 1024, r['id']
    conf_rows.append((r, pids, tids))
assert len(conf_rows) == 384

ck = torch.load(parent, map_location='cpu', weights_only=False)
assert ck['step'] == 4801 and ck['tokens'] == 2517106688
cfg = ck['config']
original = ck['model']
del ck
net = GPT(GPTConfig(**cfg['model'])).to(dev)
assert sum(p.numel() for p in net.parameters()) == 147803904
net.load_state_dict(original, strict=True)
assert net.supports_kv_cache()
log('X64 loaded')

@torch.no_grad()
def evaluate():
    net.eval()
    def loss(a, bs):
        vals = []
        for x in a.split(bs):
            logits = net(x[:, :-1])[0]
            vals.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].reshape(-1), reduction='none').reshape(len(x), -1).mean(1))
        return torch.cat(vals).double().cpu().numpy()
    eng = loss(english, 12)
    held_loss = loss(evaldata[:, :4096].reshape(-1, 512), 4)
    assert np.isfinite(eng).all() and np.isfinite(held_loss).all()
    return dict(english=float(eng.mean()), foundation=float(held_loss.mean()), domains=held_loss.reshape(8, -1).mean(1).tolist())

raw_rows = []
def norm_answer(s):
    s = s.split('\n', 1)[0].strip()
    if s.endswith('.'): s = s[:-1].rstrip()
    return ' '.join(s.casefold().split())

@torch.no_grad()
def score_confirmation(label):
    net.eval()
    # Greedy generation with exact-length batching and KV cache.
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
                nxt_list = nxt.tolist()
                for b, tid in enumerate(nxt_list):
                    if not done[b]:
                        if tid in stop_ids: done[b] = True
                        else: outs[b].append(int(tid))
                if all(done) or step_i == 47: break
                logits = net.forward_with_cache(nxt[:, None], cache)[:, -1]
            for b, (i, _) in enumerate(batch):
                generated[i] = enc.decode(outs[b], errors='replace')
    # Teacher-forced answer NLL, equal weight per prompt.
    order = sorted(range(len(conf_rows)), key=lambda i: len(conf_rows[i][1]) + len(conf_rows[i][2]))
    answer_nll = {}
    for j in range(0, len(order), 4):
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
            vals = -pred.gather(1, tgt[:, None]).squeeze(1)
            answer_nll[i] = float(vals.sum().item() / n)
    items = []
    for i, (r, pids, tids) in enumerate(conf_rows):
        text = generated[i]
        nt = norm_answer(text)
        correct = int(nt == norm_answer(r['answer']))
        item = dict(id=r['id'], stream=r['stream'], draw=r['draw'], pair_id=r['pair_id'], position=r['position'],
                    method=r['method'], generated=text, generated_norm=nt, correct=correct, nll=answer_nll[i],
                    prompt_tokens=len(pids), answer_tokens=len(tids), generated_tokens=len(token(text)))
        items.append(item)
        raw_rows.append(dict(arm=label, **item))
    def summarize(its):
        def sm(rows):
            return dict(n=len(rows), correct=sum(x['correct'] for x in rows),
                        accuracy=sum(x['correct'] for x in rows) / len(rows),
                        answer_nll=float(np.mean([x['nll'] for x in rows])))
        per = {k: sm([x for x in its if x['stream'] == k]) for k in 'ABCDEFGH'}
        flip = both = 0
        for i in range(0, len(its), 2):
            a, b = its[i], its[i + 1]
            assert a['pair_id'] == b['pair_id']
            if a['generated_norm'] != b['generated_norm']: flip += 1
            if a['correct'] and b['correct']: both += 1
        total = sm(its)
        total.update(per_stream=per, pairs=len(its) // 2, pair_flip=flip / (len(its) // 2),
                     pair_both_correct=both, pair_flip_count=flip, pair_both_count=both,
                     empty_count=sum(x['generated_norm'] == '' for x in its),
                     empty_rate=sum(x['generated_norm'] == '' for x in its) / len(its))
        return total
    summary = summarize(items)
    log('confirmation scored', label, summary['correct'], round(summary['accuracy'], 4),
        round(summary['answer_nll'], 4), 'empty', summary['empty_count'], 'flip', summary['pair_flip_count'], 'both', summary['pair_both_count'])
    return items, summary

report = dict(source=manifest['checkpoint'], gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
              replacement=quota, data=[rawsha(pilot), rawsha(fixed_stream)],
              fixed_mask_sha=rawsha(fixed_mask.astype('uint8')), fixed_answer_tokens=int(fixed_mask.sum()),
              fixed_extra=extra_counts, confirm_manifest=CONFIRM, runs={})
def write():
    report['seconds'] = time.monotonic() - start
    (out / 'report.json').write_text(json.dumps(report, allow_nan=False, indent=2))
base = evaluate()
log('baseline dev/english', base)
report['base'] = base
write()
base_items, base_summary = score_confirmation('x64')
report['base_confirmation'] = base_summary
write()

def run(label, stream, lr, stream_mask=None):
    log('start', label, lr)
    net.load_state_dict(original, strict=True)
    torch.manual_seed(62201)
    np.random.seed(62201); random.seed(62201)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1, fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    seq = torch.tensor(np.r_[50256, stream].astype('int64'), device=dev)
    mask_seq = None
    if stream_mask is not None:
        assert len(stream_mask) == len(stream)
        mask_seq = torch.tensor(np.r_[False, stream_mask.astype(bool)], dtype=torch.bool, device=dev)
    steps = len(stream) // 8192
    assert steps == 201
    ckpt = out / (label + '.pt')
    history = []
    result = dict(lr=lr, steps=0, tokens=0, checks=history, status='running')
    report['runs'][label] = result
    def save(step):
        state = dict(config=cfg, model=net.state_dict(), optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                     step=4801 + step, tokens=2517106688 + step * 8192, cursor=step * 8192, session_step=step, stream=rawsha(stream),
                     source=manifest['checkpoint'], arm=label, seed=62201)
        tmpfile = ckpt.with_suffix('.tmp')
        torch.save(state, tmpfile)
        tmpfile.replace(ckpt)
    def verify(step):
        x = torch.load(ckpt, map_location='cpu', weights_only=False)
        assert x['cursor'] == step * 8192 and x['stream'] == rawsha(stream)
        net.load_state_dict(x['model'], strict=True)
        opt.load_state_dict(x['optimizer'])
        scheduler.load_state_dict(x['scheduler'])
        scaler.load_state_dict(x['scaler'])
        torch.set_rng_state(x['rng']); torch.cuda.set_rng_state(x['cuda_rng'])
        random.setstate(x['python']); np.random.set_state(x['numpy'])
        assert all(torch.equal(p.detach().cpu(), x['model'][k]) for k, p in net.state_dict().items())
        for p, q in zip(opt.state_dict()['state'].values(), x['optimizer']['state'].values(), strict=True):
            assert all(torch.equal(p[n].cpu(), q[n]) for n in p)
        assert scheduler.last_epoch == step and torch.equal(torch.cuda.get_rng_state(), x['cuda_rng'])
    step = skips = 0
    while step < steps:
        if time.monotonic() - start > 3000:
            result['status'] = 'time_limit'
            break
        net.train()
        batch = seq[step * 8192:(step + 1) * 8192 + 1].unfold(0, 1025, 1024)
        assert batch.shape == (8, 1025)
        opt.zero_grad(set_to_none=True)
        if mask_seq is None:
            for part in batch.split(2):
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = net(part[:, :-1].contiguous(), part[:, 1:].contiguous())[1] / 4
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
        else:
            target_mask = mask_seq[step * 8192 + 1:(step + 1) * 8192 + 1].reshape(8, 1024)
            for part, mpart in zip(batch.split(2), target_mask.split(2), strict=True):
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = net(part[:, :-1].contiguous(), part[:, 1:].contiguous(), loss_mask=mpart)[1] / 4
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if not torch.isfinite(norm):
            scaler.update(); skips += 1; assert skips < 10; continue
        scaler.step(opt); scaler.update(); scheduler.step()
        step += 1
        if step in [16, 64, 128, steps]:
            scores = evaluate()
            gap = scores['english'] - base['english']
            history.append(dict(step=step, delta=gap, **scores))
            result.update(steps=step, tokens=step * 8192, skips=skips)
            log(label, step, 'delta', gap, 'held', scores['foundation'])
            if gap > .03 or scores['foundation'] > base['foundation'] or (len(history) > 1 and scores['foundation'] > history[-2]['foundation'] + .005):
                result['status'] = 'rollback'
                write()
                break
            save(step)
            if step == 16:
                verify(step)
                result['reloaded'] = True
            result['saved_step'] = step
            write()
    result['final_check'] = history[-1] if history else None
    if step == steps and result['status'] == 'running':
        result['status'] = 'completed'
    if ckpt.exists() and 'saved_step' in result:
        verify(result['saved_step'])
        result['sha256'] = sha(ckpt)
        result['saved_eval'] = evaluate()
    if result['status'] == 'running': result['status'] = 'stopped'
    log(label, result['status'], result['steps'], result['saved_step'] if 'saved_step' in result else None)
    write()
    net.zero_grad(set_to_none=True)
    return result['status'] == 'completed'

scores = {'x64': (base_items, base_summary)}
for label, stream, lr, mask in [('plain', pilot, 5e-6, None), ('fixed', fixed_stream, 5e-6, fixed_mask)]:
    run(label, stream, lr, mask)
    if 'saved_step' in report['runs'][label]:
        items, summary = score_confirmation(label)
        report['runs'][label]['confirmation'] = summary
        scores[label] = (items, summary)
    gc.collect(); torch.cuda.empty_cache()

# Frozen decision and paired bootstrap.
def stream_pair_matrix(values, pair_streams):
    outmat = np.zeros((8, 24), dtype=np.float64)
    for si, k in enumerate('ABCDEFGH'):
        vals = values[pair_streams == k]
        assert len(vals) == 24, (k, len(vals))
        outmat[si] = vals
    return outmat
pair_streams = np.array([conf_q[i]['stream'] for i in range(0, 384, 2)])
def bootstrap_diff(items_c, items_p, metric):
    ac = np.array([x[metric] for x in items_c], dtype=np.float64).reshape(192, 2).mean(1)
    ap = np.array([x[metric] for x in items_p], dtype=np.float64).reshape(192, 2).mean(1)
    mat = stream_pair_matrix(ac - ap, pair_streams)
    rng = np.random.default_rng(6302)
    idx = rng.integers(0, 24, size=(10000, 8, 24))
    draws = mat[np.arange(8)[None, :, None], idx].mean(axis=(1, 2))
    return dict(mean=float(mat.mean()), ci95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                stream_means={k: float(mat[si].mean()) for si, k in enumerate('ABCDEFGH')})
decision = None
if 'plain' in scores and 'fixed' in scores:
    pi, ps = scores['plain']; ci, cs = scores['fixed']
    plain = report['runs']['plain']; curr = report['runs']['fixed']
    # positive means curriculum better
    acc_diff = bootstrap_diff(ci, pi, 'correct')
    nll_diff = bootstrap_diff(pi, ci, 'nll')  # plain minus curriculum NLL = improvement
    per_acc = {k: cs['per_stream'][k]['accuracy'] - ps['per_stream'][k]['accuracy'] for k in 'ABCDEFGH'}
    per_nll = {k: ps['per_stream'][k]['answer_nll'] - cs['per_stream'][k]['answer_nll'] for k in 'ABCDEFGH'}
    bl = CONFIRM['baselines']
    oracle_total = sum(v['correct'] for v in bl['majority_stream_oracle'].values())
    best_shortcut = max(bl['copy_first']['correct'], bl['copy_last']['correct'],
                        bl['majority_global']['correct'], oracle_total) / 384
    retention = dict(plain_completed=plain['status'] == 'completed',
                     fixed_completed=curr['status'] == 'completed',
                     plain_english_gap=plain['saved_eval']['english'] - base['english'] if 'saved_eval' in plain else None,
                     fixed_english_gap=curr['saved_eval']['english'] - base['english'] if 'saved_eval' in curr else None,
                     plain_dev_delta=plain['saved_eval']['foundation'] - base['foundation'] if 'saved_eval' in plain else None,
                     fixed_dev_delta=curr['saved_eval']['foundation'] - base['foundation'] if 'saved_eval' in curr else None)
    retention_ok = (retention['plain_completed'] and retention['fixed_completed']
                    and retention['plain_english_gap'] is not None and retention['plain_english_gap'] <= .03
                    and retention['fixed_english_gap'] is not None and retention['fixed_english_gap'] <= .03
                    and retention['fixed_dev_delta'] is not None and retention['fixed_dev_delta'] <= 0)
    shortcut_ok = cs['accuracy'] > best_shortcut
    flip_ok = cs['pair_flip'] >= ps['pair_flip'] - .05
    empty_ok = cs['empty_rate'] <= .05
    acc_stream_ok = sum(v > 0 for v in per_acc.values()) >= 6 and min(per_acc.values()) >= -.03
    nll_stream_ok = sum(v > 0 for v in per_nll.values()) >= 6 and min(per_nll.values()) >= -.03
    acc_route = bool(retention_ok and empty_ok and acc_diff['mean'] >= .05 and acc_diff['ci95'][0] > 0 and acc_stream_ok and shortcut_ok and flip_ok)
    nll_route = bool(retention_ok and empty_ok and nll_diff['mean'] >= .10 and nll_diff['ci95'][0] > 0 and nll_stream_ok
                     and (cs['accuracy'] - ps['accuracy']) >= -.02 and shortcut_ok and flip_ok)
    decision = dict(retention=retention, retention_ok=bool(retention_ok), empty_ok=bool(empty_ok),
                    empty_rate=cs['empty_rate'], empty_count=cs['empty_count'],
                    accuracy_diff=acc_diff, nll_improvement=nll_diff,
                    per_stream_accuracy_diff=per_acc, per_stream_nll_improvement=per_nll,
                    best_shortcut=best_shortcut, shortcut_ok=bool(shortcut_ok), flip_ok=bool(flip_ok),
                    acc_stream_ok=bool(acc_stream_ok), nll_stream_ok=bool(nll_stream_ok),
                    accuracy_route=acc_route, likelihood_route=nll_route, promote=bool(acc_route or nll_route))
report['decision'] = decision
report['scores'] = {k: v[1] for k, v in scores.items()}
with (out / 'private-results.jsonl').open('w') as f:
    for row in raw_rows: f.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
report['raw_results_sha'] = sha(out / 'private-results.jsonl')
report['finished'] = True
write()
log('done', decision['promote'] if decision else None)
