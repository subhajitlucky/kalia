"""Kaggle CPU: build Kalia-Advanced-v1 (500M GPT-2 tokens) for X64 continuation."""
import re, tempfile, math, random
from collections import Counter

out = Path('/kaggle/working')
start = time.monotonic()
def log(*a): print(round(time.monotonic() - start, 1), *a, flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def checked(name, h):
    ps = []
    for p in inp.rglob(name):
        if sha(p) == h: ps.append(p)
    assert len(ps) >= 1, (name, h)
    hashes = {sha(p) for p in ps}
    assert len(hashes) == 1, (name, hashes)
    return ps[0]

enc = tiktoken.get_encoding('gpt2')
token = enc.encode_ordinary
powers = np.array([pow(1000003, i, 1 << 64) for i in range(13)], dtype=np.uint64)
def grams(ids): return np.lib.stride_tricks.sliding_window_view(ids, 13).astype(np.uint64) @ powers
def hits(ids, refs):
    if len(ids) < 13 or not len(refs): return False
    w = grams(ids)
    idx = np.searchsorted(refs, w).clip(max=len(refs) - 1)
    return bool(np.any(refs[idx] == w))

REV_FW = '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
REV_SMOL = '3ba9d605774198c5868892d7a8deda78031a781f'
REV_WIKI = 'b08601e04326c79dfdd32d625aee71d232d685c3'
FW_FILES = [f'sample/10BT/{i:03d}_00000.parquet' for i in range(14)]
PY_FILES = ['python-edu/train-00000-of-00002.parquet', 'python-edu/train-00001-of-00002.parquet']
WIKI_FILES = {
    'validation-00000-of-00001': '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
    'test-00000-of-00001': '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91',
}
TARGET_FW, TARGET_VER = 420_000_000, 80_000_000
VAL_FW, VAL_VER = 1_500_000, 320_000

def download(url, path):
    for attempt in range(4):
        try:
            if path.exists(): path.unlink()
            with requests.get(url, timeout=(30, 180), stream=True) as r:
                r.raise_for_status()
                h = hashlib.sha256()
                with path.open('wb') as f:
                    for chunk in r.iter_content(4 * 1024 * 1024):
                        f.write(chunk); h.update(chunk)
            return h.hexdigest()
        except Exception as e:
            log('download retry', url, type(e).__name__, attempt)
            if attempt == 3: raise
            time.sleep(4 * (attempt + 1))

log('building evaluation exclusion index')
parts = [np.fromfile(checked('phase1-refs.bin', PHASE1['manifest']['exclusions']), dtype='<u8'),
         np.fromfile(checked('phase3-refs.bin', CONFIRM3['files']['phase3-refs.bin']), dtype='<u8'),
         np.fromfile(checked('phase4-refs.bin', PHASE4['files']['phase4-refs.bin']), dtype='<u8')]
dev_specs = [
    ('books-01-dev.bin', BOOKS['files']['dev.bin']),
    ('math-1024-dev.bin', MM['files']['dev.bin']),
    ('lean-strict/dev.bin', LEAN['files']['dev.bin']),
    ('exact-english/dev.bin', EXACT['files']['dev.bin']),
] + [('mix/' + k + '-dev.bin', MIX['files'][k + '-dev.bin']) for k in 'EFGIRH']
for k in 'ABCDEFGH':
    dev_specs.append((k + '-dev.bin', CUR['files'][k + '-dev.bin']))
for name, h in dev_specs:
    arr = np.fromfile(checked(name, h), dtype='<u2')
    for j in range(0, len(arr), 200000):
        parts.append(grams(arr[j:j + 200012]))
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for name, digest in WIKI_FILES.items():
        p = tmp / (name + '.parquet')
        got = download(f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV_WIKI}/wikitext-103-raw-v1/{name}.parquet', p)
        assert got == digest, (name, got)
        text = ''.join(pq.read_table(p, columns=['text'])['text'].to_pylist())
        ids = np.asarray(token(text), dtype='<u2')
        for j in range(0, len(ids), 200000):
            parts.append(grams(ids[j:j + 200012]))
refs = np.unique(np.concatenate(parts))
del parts
log('evaluation reference windows', len(refs))

rng = random.Random(71701)
reject = Counter()
source_stats = {}
review = {'fineweb': [], 'verified': []}
def maybe_sample(name, obj):
    n = source_stats.get(name + '_review_seen', 0)
    source_stats[name + '_review_seen'] = n + 1
    arr = review[name]
    if len(arr) < 40: arr.append(obj)
    elif rng.randrange(n + 1) < 40: arr[rng.randrange(40)] = obj
def write_doc(fh, ids, counter, key, source, cap):
    if counter[key] >= cap: return False
    arr = np.asarray(ids, dtype='<u2')
    arr.tofile(fh)
    np.asarray([50256], dtype='<u2').tofile(fh)
    counter[key] += len(arr) + 1
    return True

train = (out / 'train.bin').open('wb')
val = (out / 'val.bin').open('wb')
cnt = Counter()
source_meta = {}

# FineWeb-Edu
log('FineWeb-Edu download')
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for rel in FW_FILES:
        if cnt['fineweb'] >= TARGET_FW and cnt['val_fineweb'] >= VAL_FW: break
        p = tmp / 'fw.parquet'
        url = f'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{REV_FW}/{rel}'
        h = download(url, p)
        pf = pq.ParquetFile(p)
        cols = set(pf.schema_arrow.names)
        use = [c for c in ['url', 'text', 'language_score', 'int_score'] if c in cols]
        log('fw shard', rel, 'bytes', p.stat().st_size, 'sha', h[:12], 'cols', use)
        docs = 0
        for batch in pf.iter_batches(batch_size=512, columns=use):
            for row in batch.to_pylist():
                if cnt['fineweb'] >= TARGET_FW and cnt['val_fineweb'] >= VAL_FW: break
                score = row.get('int_score', 0) or 0
                lang = row.get('language_score', 1.0)
                if score < 4 or (lang is not None and lang < 0.9): continue
                text = row.get('text') or ''
                if not 500 <= len(text) <= 50000 or '\ufffd' in text or 'endoftext' in text: continue
                urlv = row.get('url') or ''
                ids = token(text)
                if not 100 <= len(ids) <= 12000: continue
                if hits(np.asarray(ids, dtype='<u2'), refs):
                    reject['fineweb_eval_overlap'] += 1; continue
                keyhash = hashlib.sha256((urlv + '\n' + text[:200]).encode()).digest()
                hold = keyhash[0] == 0
                if hold:
                    if cnt['val_fineweb'] < VAL_FW:
                        write_doc(val, ids, cnt, 'val_fineweb', 'fineweb', VAL_FW)
                else:
                    if cnt['fineweb'] < TARGET_FW:
                        write_doc(train, ids, cnt, 'fineweb', 'fineweb', TARGET_FW)
                maybe_sample('fineweb', dict(url=urlv[:200], score=score, tokens=len(ids), excerpt=text[:500]))
                docs += 1
        source_meta.setdefault('fineweb', []).append(dict(file=rel, sha256=h, bytes=p.stat().st_size, url=url, revision=REV_FW, license='ODC-By-1.0', rows_seen_docs=docs))
        log('fw shard done', rel, docs)
train.flush(); val.flush()

# Verified math / STEM / proofs / textbooks (existing audited shards).
log('verified audited shards')
def copy_prefix(name, h, cap, fh, counter_key, target, source):
    arr = np.fromfile(checked(name, h), dtype='<u2')
    if counter_key is not None and cnt[counter_key] >= target: return 0
    n = len(arr)
    remaining = target - cnt[counter_key] if counter_key is not None else n
    if cap is not None: remaining = min(remaining, cap)
    if remaining < len(arr):
        stops = np.flatnonzero(arr[:remaining] == 50256)
        if len(stops): n = int(stops[-1]) + 1
        else: n = remaining
    if n <= 0: return 0
    arr[:n].tofile(fh)
    if counter_key is not None: cnt[counter_key] += n
    if source == 'verified' and len(review['verified']) < 40:
        txt = enc.decode(arr[:min(n, 1200)].tolist(), errors='replace')
        review['verified'].append(dict(file=name, tokens=int(n), excerpt=txt[:500]))
    return int(n)
ver_plan = [
    ('exact_english', 'exact-english/train.bin', EXACT['files']['train.bin'], 20_000_000),
    ('metamath', 'math-1024-train.bin', MM['files']['train.bin'], 30_000_000),
    ('openstax', 'books-01-train.bin', BOOKS['files']['train.bin'], None),
    ('lean_strict', 'lean-strict/train.bin', LEAN['files']['train.bin'], None),
] + [(f'mix_{k}', f'mix/{k}-train.bin', MIX['files'][f'{k}-train.bin'], None) for k in 'EFGIR']
ver_meta = {}
for label, name, h, cap in ver_plan:
    got = copy_prefix(name, h, cap, train, 'verified', TARGET_VER, 'verified')
    ver_meta[label] = dict(file=name, sha256=h, tokens=got, cap=cap)
    log('verified train', label, got)
for label, name, h, cap in [('exact_dev', 'exact-english/dev.bin', EXACT['files']['dev.bin'], 100_000),
                             ('math_dev', 'math-1024-dev.bin', MM['files']['dev.bin'], 100_000)] + [
                             (f'mix_{k}_dev', f'mix/{k}-dev.bin', MIX['files'][f'{k}-dev.bin'], 30_000) for k in 'EFGI']:
    if cnt['val_verified'] >= VAL_VER: break
    cap2 = min(cap, VAL_VER - cnt['val_verified'])
    got = copy_prefix(name, h, cap2, val, 'val_verified', VAL_VER, 'verified_val')
    log('verified val', label, got)
source_stats['verified'] = dict(sources=ver_meta)
train.close(); val.close()
log('counts', dict(cnt))
assert cnt['fineweb'] >= TARGET_FW * 0.999 and cnt['verified'] >= TARGET_VER * 0.95, dict(cnt)
assert cnt['val_fineweb'] >= VAL_FW * 0.99 and cnt['val_verified'] >= VAL_VER * 0.8, dict(cnt)

for name, rows in review.items():
    with (out / f'review-{name}.jsonl').open('w') as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
train_sha = sha(out / 'train.bin'); val_sha = sha(out / 'val.bin')
manifest = dict(
    dataset='kalia-advanced-v1', tokenizer='gpt2', vocab_size=50257,
    targets=dict(train=dict(fineweb=TARGET_FW, verified=TARGET_VER),
                 val=dict(fineweb=VAL_FW, verified=VAL_VER)),
    counts=dict(cnt), train_tokens=int(cnt['fineweb'] + cnt['verified']),
    val_tokens=int(cnt['val_fineweb'] + cnt['val_verified']),
    sources=dict(fineweb=source_meta['fineweb'], verified=ver_meta,
                 wikitext=dict(revision=REV_WIKI, files=WIKI_FILES)),
    eval_reference_windows=int(len(refs)),
    rejections=dict(reject),
    review_files={f'review-{k}.jsonl': sha(out / f'review-{k}.jsonl') for k in review},
    files=dict(**{'train.bin': train_sha, 'val.bin': val_sha}, **{f'review-{k}.jsonl': sha(out / f'review-{k}.jsonl') for k in review}),
    seconds=time.monotonic() - start,
)
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
log('complete', manifest['train_tokens'], manifest['val_tokens'], 'refs', len(refs))
