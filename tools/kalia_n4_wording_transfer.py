"""Continue N4 on reference-first comparisons; test on sealed paraphrases."""
from kalia_n4_equation_retrain import FRAMES, make, main, prompt

PARENT = "91066de20d73a55ecbe330cebfd50c93b31ac486d9aa89641dfd46fa1127d2ad"
WORDING = {
    'train': (
        "Using {o} for comparison, {s} has {d} {r}",
        "With {o} as the reference point, {s} has {d} {r}",
        "If we go by the count for {o}, {s} collected {d} {r}",
        "Against the tally of {o}, {s} recorded {d} {r}",
        "Start with the number for {o}: {s} counted {d} {r}",
        "For comparison consider {o}; {s} received {d} {r}",
        *FRAMES['train'],
    ),
    'dev': ("With the total held by {o} as a guide, {s} received {d} {r}",
            "Measured against {o}, {s} got {d} {r}", "{s} brought home {d} {r} than {o}"),
    'test': ("Use the tally for {o} as your starting point: {s} reports {d} {r}",
             "Viewed alongside the amount held by {o}, {s} ended up with {d} {r}",
             "Let the comparison be with {o}; the total for {s} was {d} {r}",
             "Choose {o} as the benchmark. The count for {s} comes to {d} {r}",
             "{s} went away with {d} {r} than {o}", "The amount credited to {s} was {d} {r} than the amount credited to {o}"),
}


def datasets():
    splits=[make(s,n,seed,WORDING) for s,n,seed in (
        ('train',672,17130),('dev',96,17131),('test',192,17132))]
    retention = make('test',128,9105)
    seen = {prompt(r) for r in make('train',512,9131)+make('dev',64,9104)+retention}
    unique = []
    for left, right in zip(splits[0][::2], splits[0][1::2]):
        pair = {prompt(left), prompt(right)}
        if not pair & seen:
            unique.extend((left, right))
            seen.update(pair)
    splits[0] = unique
    return splits, retention


if __name__ == '__main__':
    splits, retention = datasets()
    main(splits=splits,parent_name='equation-specialist.pt',parent_sha=PARENT,retention=retention)
