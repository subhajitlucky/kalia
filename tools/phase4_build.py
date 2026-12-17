"""Build the fresh Phase 4 confirmation set on private Kaggle CPU."""
import random, re, math, tempfile
from collections import Counter
import phase1c_ac, phase1c_bh, phase1c_de, phase1c_fg

out = Path('/kaggle/working')
start = time.monotonic()
def log(*a): print(round(time.monotonic() - start, 2), *a, flush=True)
def digest(s): return hashlib.blake2b(s.encode(), digest_size=16).digest()
def norm(s): return ' '.join(s.casefold().split())
def read(p):
    with p.open() as f: yield from map(json.loads, f)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

mods = dict(A=phase1c_ac, B=phase1c_bh, C=phase1c_ac, D=phase1c_de,
            E=phase1c_de, F=phase1c_fg, G=phase1c_fg, H=phase1c_bh)
enc = tiktoken.get_encoding('gpt2')
token = enc.encode_ordinary

REV = 'b08601e04326c79dfdd32d625aee71d232d685c3'
WIKI_TEST = 'test-00000-of-00001'
WIKI_HASH = '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'
def download(name, digest_hex, path):
    url = f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-103-raw-v1/{name}.parquet'
    for attempt in range(3):
        try:
            with requests.get(url, timeout=(15, 90), stream=True) as r:
                r.raise_for_status()
                h = hashlib.sha256()
                with path.open('wb') as f:
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk); h.update(chunk)
            if h.hexdigest() != digest_hex:
                raise ValueError('digest mismatch')
            return
        except (requests.RequestException, ValueError):
            if attempt == 2: raise
            time.sleep(2 ** attempt)

log('checking manifests and prior references')
prior_parts = [np.fromfile(checked('phase1-refs.bin', PHASE1['manifest']['exclusions']), dtype='<u8')]
prior_sources = [
    ('books-01-train.bin', BOOKS['files']['train.bin']),
    ('math-1024-train.bin', MM['files']['train.bin']),
    ('lean-strict/train.bin', LEAN['files']['train.bin']),
    ('exact-english/train.bin', EXACT['files']['train.bin']),
    ('pilot.bin', PILOT['files']['pilot.bin']),
] + [('mix/' + k + '-train.bin', MIX['files'][k + '-train.bin']) for k in 'EFGIRH']
prior_dev = [
    ('books-01-dev.bin', BOOKS['files']['dev.bin']),
    ('math-1024-dev.bin', MM['files']['dev.bin']),
    ('lean-strict/dev.bin', LEAN['files']['dev.bin']),
    ('exact-english/dev.bin', EXACT['files']['dev.bin']),
] + [('mix/' + k + '-dev.bin', MIX['files'][k + '-dev.bin']) for k in 'EFGRH']
for name, h in prior_sources + prior_dev:
    arr = np.fromfile(checked(name, h), dtype='<u2')
    for j in range(0, len(arr), 200000):
        prior_parts.append(grams(arr[j:j + 200012]))
refs = np.unique(np.concatenate(prior_parts))
del prior_parts
log('prior reference windows', len(refs))
refs_prose = np.unique(np.concatenate([refs, np.fromfile(checked('phase3-refs.bin', CONFIRM3['files']['phase3-refs.bin']), dtype='<u8')]))
log('prose reference windows', len(refs_prose))

log('loading existing Phase 1C question hashes')
existing = set()
for k in 'ABCDEFGH':
    for split in ['train', 'dev']:
        for row in read(checked(f'{k}-{split}.jsonl', CUR['files'][f'{k}-{split}.jsonl'])):
            existing.add(bytes.fromhex(row[4]))
for row in read(checked('questions.jsonl', CONFIRM3['files']['questions.jsonl'])):
    existing.add(bytes.fromhex(row['qhash']))
assert len(existing) == 1604000 + 384, len(existing)
log('existing question hashes plus Phase 3', len(existing))

methods = {k: sorted(CUR['stats'][k]['train']) for k in 'ABCDEFGH'}
questions = []
reject = Counter()
seen_new = set()
seed_map = {}
DRAWS = 2
PAIRS_PER_STREAM = 12
for draw in range(DRAWS):
    for k in 'ABCDEFGH':
        base = ord(k) * 10_000_000 + 300_000_000 + draw * 10_000_000
        seed_map[f'{k}-d{draw}'] = base
        cursor = base
        for p in range(PAIRS_PER_STREAM):
            target = methods[k][p % len(methods[k])]
            pair = []
            while len(pair) < 2:
                seed = cursor; cursor += 1
                if cursor - base > 2_000_000: raise RuntimeError(('seed exhaustion', k, draw, p))
                rng = random.Random(seed)
                item = mods[k].generate(k, rng)
                if not item:
                    reject['degenerate'] += 1; continue
                m, key, q, steps, y = item
                if m != target:
                    reject['method'] += 1; continue
                answer = str(y)
                qh = digest(norm(q))
                if qh in existing or qh in seen_new:
                    reject['qhash'] += 1; continue
                if not q.strip() or not answer.strip():
                    reject['empty'] += 1; continue
                if pair and norm(answer) == norm(pair[0]['answer']):
                    reject['same_answer'] += 1; continue
                prompt = f'Question: {q}\nAnswer:'
                ids = np.asarray(token(prompt) + token(' ' + answer), dtype='<u2')
                if not 6 <= len(ids) <= 600:
                    reject['length'] += 1; continue
                if hits(ids, refs):
                    reject['overlap_prior'] += 1; continue
                pair.append(dict(stream=k, draw=draw, pair_local=p, method=m, seed=seed,
                                 question=q, answer=answer, prompt=prompt, qhash=qh.hex()))
                seen_new.add(qh)
            for pos, row in enumerate(pair):
                row['position'] = pos
                row['pair_id'] = f'{k}-d{draw}-p{p}'
                row['id'] = len(questions)
                questions.append(row)
        log('generated', k, 'draw', draw, 'total', len(questions))
assert len(questions) == DRAWS * 8 * PAIRS_PER_STREAM * 2
assert len({r['qhash'] for r in questions}) == len(questions)
assert len({r['prompt'] for r in questions}) == len(questions)

log('selecting fresh WikiText passages')
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    wiki = tmp / 'test.parquet'
    download(WIKI_TEST, WIKI_HASH, wiki)
    lines = pq.read_table(wiki, columns=['text'])['text'].to_pylist()
rng = random.Random(62318)
order = list(range(len(lines))); rng.shuffle(order)
english = []
seen_windows = set(); seen_offsets = set()
for offset_i in range(16):
    if len(english) == 500: break
    for j in order:
        if len(english) == 500: break
        if (j, offset_i) in seen_offsets: continue
        s = lines[j].strip()
        if len(s) < 350 or s.startswith('=') or '<unk>' in s: continue
        xx = token(s)
        start = offset_i * 96
        if len(xx) < start + 96: continue
        xx = xx[start:start + 96]
        k = tuple(xx)
        if k in seen_windows: continue
        if hits(np.asarray(xx, dtype='<u2'), refs_prose): continue
        try: enc.decode(xx, errors='strict')
        except UnicodeDecodeError: continue
        seen_offsets.add((j, offset_i)); seen_windows.add(k)
        english.append(dict(line=j, offset=offset_i * 96, ids=xx))
    log('english pass', offset_i, len(english))
assert len(english) == 500
log('fresh english selected', len(english), 'source lines', len({r['line'] for r in english}))

# Confirm English passages do not match any foundation training window.
qgrams = np.unique(np.concatenate([grams(np.asarray(r['ids'], dtype='<u2')) for r in english]))
for k in 'ABCDEFGH':
    a = np.fromfile(checked(f'{k}-train.bin', CUR['files'][f'{k}-train.bin']), dtype='<u2')
    for j in range(0, len(a), 200000):
        g = np.sort(grams(a[j:j + 200012]))
        idx = np.searchsorted(g, qgrams).clip(max=len(g) - 1)
        assert not np.any(g[idx] == qgrams), (k, j)
log('english checked against foundation training windows')

# Freeze the new confirmation reference index.
ref_parts = [grams(np.asarray(token(r['prompt'] + ' ' + r['answer']), dtype='<u2')) for r in questions]
ref_parts += [grams(np.asarray(r['ids'], dtype='<u2')) for r in english]
conf_refs = np.unique(np.concatenate(ref_parts)).astype('<u8')
conf_refs.tofile(out / 'phase4-refs.bin')

# Baselines and pair diagnostics.
for r in questions:
    ns = ints = re.findall(r'-?\d+', r['question'])
    r['answer_norm'] = norm(r['answer'])
    r['copy_first'] = norm(ns[0]) if ns else ''
    r['copy_last'] = norm(ns[-1]) if ns else ''
def acc(rows, key):
    return sum(norm(str(r[key])) == r['answer_norm'] for r in rows)
by_stream = {k: [r for r in questions if r['stream'] == k] for k in 'ABCDEFGH'}
from collections import Counter as C2
global_major = C2(r['answer_norm'] for r in questions).most_common(1)[0][0]
stream_major = {k: C2(r['answer_norm'] for r in rows).most_common(1)[0][0] for k, rows in by_stream.items()}
baselines = dict(
    copy_first=dict(correct=acc(questions, 'copy_first'), n=len(questions)),
    copy_last=dict(correct=acc(questions, 'copy_last'), n=len(questions)),
    majority_global=dict(answer=global_major, correct=sum(r['answer_norm'] == global_major for r in questions), n=len(questions)),
    majority_stream_oracle={k: dict(answer=stream_major[k], correct=sum(r['answer_norm'] == stream_major[k] for r in rows), n=len(rows)) for k, rows in by_stream.items()},
)
by_id = {r['id']: r for r in questions}
pair_flip = pair_both = 0
for a, b in zip(questions[0::2], questions[1::2]):
    assert a['pair_id'] == b['pair_id'] and a['method'] == b['method']
    if a['copy_last'] != b['copy_last']: pair_flip += 1
    if a['copy_last'] == a['answer_norm'] and b['copy_last'] == b['answer_norm']: pair_both += 1
baselines['copy_last_pairs'] = dict(pairs=len(questions)//2, flip=pair_flip, both_correct=pair_both)
log('baselines', baselines)

# Write private question/English files and review samples.
with (out / 'questions.jsonl').open('w') as f:
    for r in questions:
        row = {k: r[k] for k in ['id', 'stream', 'draw', 'pair_id', 'pair_local', 'position', 'method', 'seed', 'question', 'answer', 'prompt', 'qhash']}
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
with (out / 'english.jsonl').open('w') as f:
    for r in english:
        f.write(json.dumps(r, sort_keys=True, allow_nan=False) + '\n')
for k in 'ABCDEFGH':
    rows = by_stream[k][:40]
    (out / f'review-{k}.txt').write_text('\n\n'.join(
        f"{i+1} {r['method']} draw{r['draw']} {r['seed']}\n{r['question']}\nAnswer: {r['answer']}"
        for i, r in enumerate(rows)))

manifest = dict(
    protocol='docs/preregistrations/2026-12-17-x64-phase4-direct-answer.md',
    seeds=dict(question_base=seed_map, english=62318),
    counts=dict(prompts=len(questions), pairs=len(questions)//2, draws=DRAWS,
                pairs_per_stream_per_draw=PAIRS_PER_STREAM,
                per_stream={k: len(v) for k, v in by_stream.items()},
                english=len(english), english_targets=len(english) * 96),
    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in ['.jsonl', '.bin', '.txt']},
    sources=dict(phase1_refs=PHASE1['manifest']['exclusions'], phase3_refs=CONFIRM3['files']['phase3-refs.bin'], books=BOOKS['files']['train.bin'],
                 math=MM['files']['train.bin'], lean=LEAN['files']['train.bin'],
                 exact=EXACT['files']['train.bin'], mix=MIX['files']['E-train.bin'],
                 pilot=PILOT['files']['pilot.bin'], wiki=WIKI_HASH,
                 phase1c=CUR['files']['A-train.bin']),
    exclusions=dict(prior_refs_windows=int(len(refs)),
                    confirmation_refs_windows=int(len(conf_refs)),
                    confirmation_refs_sha=sha(out / 'phase4-refs.bin'), phase3_refs=CONFIRM3['files']['phase3-refs.bin'],
                    prose_reference_windows=int(len(refs_prose)),
                    existing_question_hashes_checked=len(existing),
                    rejections=dict(reject) | dict(english_reference_overlap=0)),
    baselines=baselines,
    wording_limitation='same eight procedural template families as Phase 1C training; fresh seeds, operands, combinations and exact records only; not out-of-template transfer',
    seconds=time.monotonic() - start,
)
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
log('complete', manifest['counts'], 'refs', manifest['exclusions']['confirmation_refs_windows'])
