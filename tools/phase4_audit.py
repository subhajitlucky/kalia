"""Independent Kaggle CPU audit of the fresh Phase 3 confirmation set."""
import phase1c_ac, phase1c_bh, phase1c_de, phase1c_fg

out = Path('/kaggle/working')
start = time.monotonic()
def log(*a): print(round(time.monotonic() - start, 2), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def digest(s): return hashlib.blake2b(s.encode(), digest_size=16).digest()
def norm(s): return ' '.join(s.casefold().split())
def read(p):
    with p.open() as f: yield from map(json.loads, f)
def checked(name, h):
    ps = []
    for p in inp.rglob(name):
        if sha(p) == h: ps.append(p)
    assert len(ps) == 1, (name, len(ps))
    return ps[0]
enc = tiktoken.get_encoding('gpt2')
mods = dict(A=phase1c_ac, B=phase1c_bh, C=phase1c_ac, D=phase1c_de,
            E=phase1c_de, F=phase1c_fg, G=phase1c_fg, H=phase1c_bh)

log('verifying manifest file hashes')
for name, h in META['files'].items(): checked(name, h)
log('replaying questions and checking pairs')
rows = list(read(checked('questions.jsonl', META['files']['questions.jsonl'])))
assert len(rows) == META['counts']['prompts'] == 384
assert [r['id'] for r in rows] == list(range(len(rows)))
seen_qh = set(); answers = set(); prompts = set(); per_stream = Counter(); per_stream_draw = Counter()
methods_by_stream = {k: set() for k in 'ABCDEFGH'}
for r in rows:
    assert r['stream'] in 'ABCDEFGH' and r['draw'] in (0, 1) and r['position'] in (0, 1)
    assert 0 <= r['pair_local'] < META['counts']['pairs_per_stream_per_draw']
    method, key, q, steps, y = mods[r['stream']].generate(r['stream'], random.Random(r['seed']))
    assert (method, q, str(y)) == (r['method'], r['question'], r['answer']), r['id']
    assert r['prompt'] == f"Question: {q}\nAnswer:"
    qh = digest(norm(q)).hex()
    assert qh == r['qhash'] and qh not in seen_qh, r['id']
    seen_qh.add(qh)
    assert validate(method, key, q, str(y)) is True, (r['id'], method)
    ids = enc.encode_ordinary(r['prompt'] + ' ' + str(y))
    assert 6 <= len(ids) <= 600 and 50256 not in ids, r['id']
    assert r['prompt'] not in prompts; prompts.add(r['prompt'])
    per_stream[r['stream']] += 1; per_stream_draw[(r['stream'], r['draw'])] += 1
    methods_by_stream[r['stream']].add(method)
assert all(per_stream[k] == 48 for k in 'ABCDEFGH'), per_stream
assert all(per_stream_draw[k, d] == 24 for k in 'ABCDEFGH' for d in (0, 1))
for k in 'ABCDEFGH':
    assert methods_by_stream[k] == set(CUR['stats'][k]['train']), (k, methods_by_stream[k])
pairs = {}
for i in range(0, len(rows), 2):
    a, b = rows[i], rows[i + 1]
    assert a['id'] == i and b['id'] == i + 1 and a['position'] == 0 and b['position'] == 1
    assert a['pair_id'] == b['pair_id'] and a['stream'] == b['stream'] and a['method'] == b['method']
    assert a['draw'] == b['draw'] and a['pair_local'] == b['pair_local']
    assert norm(a['answer']) != norm(b['answer']) and a['question'] != b['question']
    pairs[a['pair_id']] = (a, b)
assert len(pairs) == 192
log('checking disjointness from existing Phase 1C questions')
existing = set()
for k in 'ABCDEFGH':
    for split in ['train', 'dev']:
        for row in read(checked(f'{k}-{split}.jsonl', CUR['files'][f'{k}-{split}.jsonl'])):
            existing.add(bytes.fromhex(row[4]))
assert len(existing) == 1604000
p3_rows = list(read(checked('questions.jsonl', CONFIRM3['files']['questions.jsonl'])))
assert len(p3_rows) == 384
p3_hashes = {bytes.fromhex(r['qhash']) for r in p3_rows}
assert len(p3_hashes) == 384
assert not any(bytes.fromhex(h) in existing or bytes.fromhex(h) in p3_hashes for h in seen_qh)
log('checking English windows and reference index')
eng = list(read(checked('english.jsonl', META['files']['english.jsonl'])))
assert len(eng) == 500 and len({(r['line'], r.get('offset', 0)) for r in eng}) == 500
seen_ids = set(); text_count = 0
for r in eng:
    ids = r['ids']
    assert len(ids) == 96 and all(isinstance(x, int) and 0 <= x < 50256 for x in ids)
    assert tuple(ids) not in seen_ids; seen_ids.add(tuple(ids))
    enc.decode(ids, errors='strict'); text_count += 1
assert text_count == 500
refs = np.fromfile(checked('phase4-refs.bin', META['files']['phase4-refs.bin']), dtype='<u8')
parts = [grams(np.asarray(enc.encode_ordinary(r['prompt'] + ' ' + r['answer']), dtype='<u2')) for r in rows]
parts += [grams(np.asarray(r['ids'], dtype='<u2')) for r in eng]
expected_refs = np.unique(np.concatenate(parts)).astype('<u8')
assert np.array_equal(refs, expected_refs) and len(refs) == META['exclusions']['confirmation_refs_windows']
# baselines
for r in rows:
    ns = re.findall(r'-?\d+', r['question'])
    r['answer_norm'] = norm(r['answer'])
    r['copy_first'] = norm(ns[0]) if ns else ''
    r['copy_last'] = norm(ns[-1]) if ns else ''
def acc(key): return sum(norm(str(r[key])) == r['answer_norm'] for r in rows)
assert acc('copy_first') == META['baselines']['copy_first']['correct']
assert acc('copy_last') == META['baselines']['copy_last']['correct']
from collections import Counter as C2
gm = C2(r['answer_norm'] for r in rows).most_common(1)[0][0]
assert gm == META['baselines']['majority_global']['answer']
assert sum(r['answer_norm'] == gm for r in rows) == META['baselines']['majority_global']['correct']
flip = both = 0
for a, b in pairs.values():
    if a['copy_last'] != b['copy_last']: flip += 1
    if a['copy_last'] == a['answer_norm'] and b['copy_last'] == b['answer_norm']: both += 1
assert flip == META['baselines']['copy_last_pairs']['flip']
assert both == META['baselines']['copy_last_pairs']['both_correct']
# review files
for k in 'ABCDEFGH':
    text = checked(f'review-{k}.txt', META['files'][f'review-{k}.txt']).read_text()
    blocks = re.split(r'\n\n(?=\d+ )', text.strip())
    assert len(blocks) == 40, (k, len(blocks))
    expected = [r for r in rows if r['stream'] == k][:40]
    for i, (block, r) in enumerate(zip(blocks, expected), 1):
        header, qline, aline = block.split('\n')
        assert header == f"{i} {r['method']} draw{r['draw']} {r['seed']}"
        assert qline == r['question'] and aline == f"Answer: {r['answer']}"
report = dict(status='passed', seconds=time.monotonic() - start, files=len(META['files']),
              questions=len(rows), pairs=len(pairs), english=len(eng), english_targets=len(eng) * 96,
              unique_question_hashes=len(seen_qh), confirmation_ref_windows=int(len(refs)),
              methods_by_stream={k: sorted(v) for k, v in methods_by_stream.items()},
              baselines=META['baselines'])
(out / 'audit.json').write_text(json.dumps(report, indent=2, sort_keys=True))
log('passed', report['questions'], report['pairs'], report['english'], report['confirmation_ref_windows'])
