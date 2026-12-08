"""Frozen N4 relational arithmetic diagnostic; no checkpoint writes."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
DEPTHS = (6, 19, 31, 38)
N4 = 'b9f6dff3c3cbce534cfb54f8c3fc04b41aadd08914471d1841934f681a03ecf5'
FRAMES = (
    ("{a} has {n} cards. {s} has {d} {r} cards than {o}. How many cards does {b} have?",
     "{a} owns {n} pins. {s} owns {d} {r} pins than {o}. Find the number of pins owned by {b}.",
     "There are {n} stamps in {a}'s collection. {s} collected {d} {r} stamps than {o}. How many did {b} collect?"),
    ("{a} counted {n} tickets. Compared with {o}, {s} has {d} {r} tickets. How many does {b} have?",),
    ("{s} holds {d} {r} coins than {o}. If {a} holds {n} coins, how many coins is {b} holding?",
     "We know {a} picked {n} apples. Relative to {o}, {s} picked {d} {r} apples. Give the apple count for {b}."),
)


def dataset():
    rng = random.Random(7214)
    rows = []
    for split, frames, count in zip(('train', 'dev', 'test'), FRAMES, (180, 60, 100)):
        for pair in range(count):
            a, b = rng.sample(('Dev', 'Mira', 'Ana', 'Ivo', 'Lina', 'Sam', 'Tara', 'Lee'), 2)
            n, d = rng.randrange(15, 100), rng.randrange(2, 14)
            more = (pair // len(frames)) % 2 == 0
            plus_first = rng.choice((True, False))
            ops = ['+', '-'] if plus_first else ['-', '+']
            for inverse in (False, True):
                question = frames[pair % len(frames)].format(
                    a=a, b=b, n=n, d=d, s=a if inverse else b, o=b if inverse else a,
                    r='more' if more else 'fewer')
                plus = more != inverse
                prompt = f"Q: {question}\nA) {n} {ops[0]} {d}\nB) {n} {ops[1]} {d}\nAnswer:"
                rows.append(dict(split=split, pair=pair, question=question, prompt=prompt,
                                 plus=int(plus), plus_first=plus_first))
    assert len({r['prompt'] for r in rows}) == len(rows)
    return rows


def metrics(pred, gold):
    matches = np.asarray(pred) == gold
    return dict(correct=int(matches.sum()), pairs=int(matches.reshape(-1, 2).all(axis=1).sum()),
                total_pairs=len(matches)//2)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import torch
    import tiktoken
    from model import GPT, GPTConfig
    torch.set_num_threads(4)
    enc = tiktoken.get_encoding('gpt2')
    paths = [p for p in Path('/kaggle/input').rglob('ckpt.pt')
             if 'kalia-n4-train-b' in p.parts and p.parent.name == 'n4out']
    path, = paths
    with path.open('rb') as fh:
        assert hashlib.file_digest(fh, 'sha256').hexdigest() == N4
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = GPT(GPTConfig(**ck['config']['model']))
    model.load_state_dict(ck['model'])
    del ck
    model.eval()
    rows = dataset()
    feats = {depth: [] for depth in DEPTHS}
    ordinary = []
    choices = [enc.encode_ordinary(x) for x in (' A', ' B')]
    assert all(len(c) == 1 for c in choices)
    for start in range(0, len(rows), 8):
        batch = rows[start:start+8]
        ids = [enc.encode_ordinary(r['prompt']) for r in batch]
        qids = [enc.encode_ordinary('Q: '+r['question']) for r in batch]
        assert all(x[:len(q)] == q for x,q in zip(ids,qids))
        positions = torch.tensor([len(q)-1 for q in qids])
        batch_idx = torch.arange(len(batch))
        handles = []
        for depth in DEPTHS:
            def collect(module, inputs, output, depth=depth):
                feats[depth].extend(output[batch_idx, positions].detach().numpy().copy())
            handles.append(model.blocks[depth-1].register_forward_hook(collect))
        inputs = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids], batch_first=True)
        with torch.inference_mode():
            logits = model(inputs)[0][batch_idx, [len(x)-1 for x in ids]]
        for handle in handles:
            handle.remove()
        letters = logits[:, [x[0] for x in choices]].argmax(-1).tolist()
        ordinary.extend(int((letter == 0) == row['plus_first']) for letter,row in zip(letters,batch))
    labels = np.array([r['plus'] for r in rows])
    masks = {s: np.array([r['split']==s for r in rows]) for s in ('train','dev','test')}
    dev, test = masks['dev'], masks['test']
    results = {}
    predictions = {}
    for depth in DEPTHS:
        x = np.stack(feats[depth])
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        probe.fit(x[masks['train']], labels[masks['train']])
        predictions[depth] = probe.predict(x)
        results[depth] = metrics(predictions[depth][dev], labels[dev])
    best = max(DEPTHS, key=lambda d: results[d]['pairs'])
    report = dict(checkpoint=N4, dev=results, selected=best,
                  test_probe=metrics(predictions[best][test],labels[test]),
                  test_final_layer=metrics(predictions[38][test],labels[test]),
                  test_ordinary=metrics(np.array(ordinary)[test],labels[test]))
    for i,row in enumerate(rows):
        row.update(ordinary=ordinary[i], probe=int(predictions[best][i]))
    Path('equation-probe.json').write_text(json.dumps(dict(report=report, rows=rows)))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
