"""Ordering arguments checked against all schedules."""
from itertools import permutations

def generate(rng):
    names=rng.sample("Asha Ben Cara Dev Elena Finn Grace Hari Isha Jamal Kira Luis Mina Noel Oona Priya Rosa Sam Tao Vera Will Yara Zoe".split(),6)
    edges=[(a,b) for i,a in enumerate(names) for b in names[i+1:] if rng.random()<.42]
    if len(edges)<4: return
    a,b=rng.sample(names,2)
    if (a,b) in edges or (b,a) in edges: return
    reach={x:set() for x in names}
    for x,y in edges: reach[x].add(y)
    for k in names:
        for x in names:
            if k in reach[x]: reach[x].update(reach[k])
    possible=[p for p in permutations(sorted(names)) if all(p.index(x)<p.index(y) for x,y in edges)]
    n=sum(p.index(a)<p.index(b) for p in possible)
    if not possible or (n==len(possible))!=(b in reach[a]) or (n==0)!=(a in reach[b]):
        raise ArithmeticError("order")
    task="Six speakers each give one talk in distinct time slots. "+" ".join(f"{x} speaks before {y}." for x,y in sorted(edges))+" The speakers are "+", ".join(sorted(names))+f". Must {a} speak before {b}, is that impossible, or can either order occur?"
    if 0<n<len(possible):
        return task,["To show that neither order is forced, it suffices to give two schedules satisfying every constraint.",
                     f"One schedule with {a} first among the two is "+", ".join(next(p for p in possible if p.index(a)<p.index(b)))+".",
                     f"Reversing their relative order is possible in this schedule: "+", ".join(next(p for p in possible if p.index(b)<p.index(a)))+".",
                     "Both respect every stated precedence, so either order can occur."],"witnesses"
    x,y=(a,b) if n else (b,a)
    path=[x]
    while path[-1]!=y:
        path.append(next(t for s,t in edges if s==path[-1] and (t==y or y in reach[t])))
    return task,["Follow the stated precedence constraints to form the chain "+" → ".join(path)+".",
                 f"By transitivity, {x} must speak before {y}.",
                 "A consistent schedule is "+", ".join(possible[0])+".",
                 f"Therefore the proposed order of {a} before {b} is "+("necessary." if n else "impossible.")],"transitivity"
