"""Step 4 experimental design and deterministic generated-answer grading."""
import random
import re

SEEDS=(4111,4112)
NAMES=("manual","research")
DIGEST="561cee321fb04e4dc6b3056f6551dde4b944e17e6a15f5b9efe3d92ec8e37633"


def order(seed,recipe):
    rng=random.Random(seed)
    start=SEEDS.index(seed)*96
    if recipe=="control":
        start=192+SEEDS.index(seed)*64
    counts={"manual":(96,32),"research":(32,96),"control":(64,64)}[recipe]
    pools=[]
    for kind,n in zip(NAMES,counts):
        pool=list(range(start,start+(64 if recipe=="control" else 96)))
        rng.shuffle(pool)
        pools.append([(kind,i) for i in pool[:n]])
    batches=[]
    for _ in range(32):
        batch=[pool.pop() for pool,n in zip(pools,counts) for _ in range(n//32)]
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def questions():
    rows=[]
    for i in range(16):
        a,b=31+i,3+(i*7)%13
        op="+" if i%2==0 else "-"
        rows.append(("arithmetic",f"Calculate {a} {op} {b}.",str(a+b if i%2==0 else a-b)))
        first,second=("Neel","Tess") if i%2 else ("Tess","Neel")
        q=f"Neel owns {a} beads. {first} owns {b} {'more' if i%4<2 else 'fewer'} beads than {second}. How many beads does Tess own?"
        rows.append(("roles",q,str(a+b if (first=="Tess")== (i%4<2) else a-b)))
    return [dict(task=t,prompt=f"Q: {q} End with 'Final answer:' and the number.\nA:",gold=g) for t,q,g in rows]


def parse(raw):
    explicit=re.findall(r"(?im)(?:final answer\s*:|the answer is)\s*([+-]?\d+)(?![\w]|[.,]\d)",raw)
    if explicit:
        return explicit[-1]
    line=raw.strip().split("\n",1)[0].strip()
    match=re.fullmatch(r"([+-]?\d+)\s*[.!]?",line)
    return match[1] if match else None

CONFIRM="73f0719626fd6abd38492ba89fdc19f5feaa14669b911faff9a9f61296e068d1"
RATES={"adam":3e-5,"medium":1e-5,"small":5e-6}
