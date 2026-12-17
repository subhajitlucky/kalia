"""Zero-GPU Kaggle CPU diagnostic of Phase 3 empty and repeated generations."""
import numpy as np, torch, tiktoken, random, json
from collections import Counter, defaultdict
from model import GPT, GPTConfig
start = time.monotonic()
out = Path('/kaggle/working')
assert not torch.cuda.is_available()
torch.set_num_threads(4)
def log(*a): print(round(time.monotonic() - start, 1), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def read(p):
    with p.open() as f: return list(map(json.loads, f))
def find(name):
    ps = list(inp.rglob(name))
    assert ps, name
    return ps
enc = tiktoken.get_encoding('gpt2')
token = enc.encode_ordinary
questions = read(find('questions.jsonl')[0])
assert len(questions) == 384 and sha(find('questions.jsonl')[0]) == CONFIRM['files']['questions.jsonl']
report_path = find('report.json')[0]
gpu_report = json.loads(report_path.read_text())
raw_path = [p for p in find('private-results.jsonl') if sha(p) == gpu_report['raw_results_sha']][0]
raw = read(raw_path)
assert len(raw) == 3 * 384
by_arm = defaultdict(dict)
for r in raw: by_arm[r['arm']][r['id']] = r
stop_ids = {50256} | set(token('\n'))
diag = dict(seconds=0, arms={}, empty_summary={}, repeated_summary={})
for arm in ['plain', 'curriculum']:
    log('loading', arm)
    p = [q for q in find(arm + '.pt') if sha(q) == gpu_report['runs'][arm]['sha256']][0]
    ck = torch.load(p, map_location='cpu', weights_only=False)
    assert ck['step'] == 4801 + 201 and ck['arm'] == arm
    model = GPT(GPTConfig(**ck['config']['model'])).eval()
    model.load_state_dict(ck['model'], strict=True)
    del ck
    assert sum(x.numel() for x in model.parameters()) == 147803904
    groups = defaultdict(list)
    for r in questions: groups[len(token(r['prompt']))].append((r['id'], token(r['prompt'])))
    first = {}
    with torch.no_grad():
        for L, items in sorted(groups.items()):
            for j in range(0, len(items), 16):
                batch = items[j:j + 16]
                x = torch.tensor([s for _, s in batch], dtype=torch.long)
                logits = model(x)[0][:, -1]
                assert torch.isfinite(logits).all()
                top = logits.topk(5, dim=-1)
                for b, (i, _) in enumerate(batch):
                    ids = top.indices[b].tolist(); probs = top.values[b].softmax(-1).tolist()
                    lp = logits[b].log_softmax(-1)
                    first[i] = dict(token_ids=ids, texts=[enc.decode([u]) for u in ids], probs=probs,
                                    eos_logp=float(lp[50256].item()),
                                    stop_logp=float(torch.logsumexp(lp[list(stop_ids)], 0).item()))
    first_tokens = {i: first[i]['token_ids'][0] for i in first}
    rows = [by_arm[arm][i] for i in range(384)]
    empty = [r for r in rows if r['generated'] == '']
    nonempty = [r for r in rows if r['generated'] != '']
    empty_tokens = Counter(first_tokens[r['id']] for r in empty)
    empty_token_texts = {str(k): (enc.decode([k]), v) for k, v in empty_tokens.items()}
    all_tokens = Counter(first_tokens.values())
    by_method = Counter((r['stream'], r['method']) for r in empty)
    by_stream = Counter(r['stream'] for r in empty)
    # Top repeated nonempty outputs and identical pairs.
    outputs = Counter(r['generated_norm'] for r in rows if r['generated_norm'] != '')
    rep = outputs.most_common(15)
    same_pairs = 0; same_pairs_nonempty = 0; repeat_ids = []
    for i in range(0, 384, 2):
        a, b = by_arm[arm][i], by_arm[arm][i + 1]
        if a['generated_norm'] == b['generated_norm']:
            same_pairs += 1
            if a['generated_norm'] != '': same_pairs_nonempty += 1
    # Count first-token predictions for empty and for all.
    nonempty_tokens = Counter(first_tokens[r['id']] for r in nonempty)
    diag['arms'][arm] = dict(
        sha=gpu_report['runs'][arm]['sha256'],
        n=len(rows), empty=len(empty), nonempty=len(nonempty),
        empty_first_tokens=empty_token_texts,
        empty_stop_share=float(sum(empty_tokens[k] for k in stop_ids) / max(1, len(empty))),
        empty_eos_count=int(empty_tokens.get(50256, 0)),
        empty_newline_count=int(sum(empty_tokens[k] for k in set(token('\n')))),
        empty_by_stream=dict(by_stream), empty_by_method={f'{a}/{b}': v for (a, b), v in sorted(by_method.items())},
        all_first_top=[[enc.decode([k]), v] for k, v in all_tokens.most_common(10)],
        nonempty_first_top=[[enc.decode([k]), v] for k, v in nonempty_tokens.most_common(10)],
        empty_mean_stop_logp=float(np.mean([first[r['id']]['stop_logp'] for r in empty])) if empty else None,
        empty_mean_eos_logp=float(np.mean([first[r['id']]['eos_logp'] for r in empty])) if empty else None,
        nonempty_mean_stop_logp=float(np.mean([first[r['id']]['stop_logp'] for r in nonempty])) if nonempty else None,
        same_output_pairs=same_pairs, same_nonempty_pairs=same_pairs_nonempty,
        top_repeated_nonempty=[[k[:120], v] for k, v in rep],
        first_token_by_id={str(i): dict(token_id=first_tokens[i], text=enc.decode([first_tokens[i]]),
                                         top3_texts=first[i]['texts'][:3], top3_probs=[round(x, 4) for x in first[i]['probs'][:3]])
                           for i in range(384)})
    log(arm, 'empty', len(empty), 'empty_stop_share', diag['arms'][arm]['empty_stop_share'],
        'eos', diag['arms'][arm]['empty_eos_count'], 'newline', diag['arms'][arm]['empty_newline_count'],
        'same pairs', same_pairs, 'nonempty', same_pairs_nonempty)
    del model
diag['seconds'] = time.monotonic() - start
(out / 'diag.json').write_text(json.dumps(diag, indent=2, allow_nan=False))
log('complete')
