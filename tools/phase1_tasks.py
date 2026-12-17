"""Private development probes. Four counterfactuals per group, all keys hidden."""
import random, math, itertools
from fractions import Fraction as Q

def family(i,r):
    a,b,c,d=r.sample(range(2,13),4)
    x,y,z=sorted(r.sample(range(1,10),3))
    p=r.choice([11,13,17,19,23,29,31,37,41,43])
    def item(name,q,ans,oracle):
        assert ans==oracle,(name,q,ans,oracle)
        return name,q,int(ans)
    if i==0: return lambda t:item('balance',f'A van carries {a} boxes of {b} books and delivers {t} books. Books remaining:',a*b-t,sum([b]*a+[-t]))
    if i==1: return lambda t:item('reverse',f'After tripling a number and adding {a}, the result is {3*t+a}. The original number is',t,next(n for n in range(50) if 3*n+a==3*t+a))
    if i==2: return lambda t:item('perimeter',f'A rectangle has length {t+b} and width {b}. Its perimeter is',2*t+4*b,sum([t+b,b]*2))
    if i==3: return lambda t:item('remainder',f'Dividing {t*a+b} by {p} gives a remainder of',(t*a+b)%p,t*a+b-p*((t*a+b)//p))
    if i==4: return lambda t:item('average',f'The arithmetic mean of {t}, {t+a} and {t+3*b-a} is',t+b,Q(t+t+a+t+3*b-a,3))
    if i==5:
        def det(t):
            det2=t*b-a*c
            return item('determinant',f'The determinant of the matrix with rows ({t}, {a}) and ({c}, {b}) is',det2,(t+a)*(b-c)-a*b+t*c)
        return det
    if i==7:
        def inv(t):
            u=t%p or 1
            return item('inverse',f'The least positive multiplicative inverse of {u} modulo {p} is',pow(u,-1,p),next(k for k in range(1,p) if k*u%p==1))
        return inv
    if i==8: return lambda t:item('integral',f'The integral of {2*a}x + {t} from 0 to {x} equals',a*x*x+t*x,sum(a*(2*j+1)+t for j in range(x)))
    if i==9: return lambda t:item('torque',f'A perpendicular force of {t} newtons acts {a} metres from a pivot. Torque magnitude in newton metres:',a*t,sum([a]*t))
    if i==10: return lambda t:item('acceleration',f'A cart starts at {a} m/s and accelerates at {x} m/s squared for {t} seconds along its motion. Final speed in m/s:',a+x*t,sum([a]+[x]*t))
    if i==11: return lambda t:item('gear',f'A gear with {a*4} teeth drives one with {a*4*b} teeth. At {b*t} input rpm the output speed in rpm is',t,Q(a*4*b*t,a*4*b))
    if i==12:
        v=sorted(r.sample(range(1,35),10))
        import bisect
        return lambda t:item('search',f'In {v}, the count of entries strictly less than {t} is',bisect.bisect_left(v,t),sum(j<t for j in v))
    if i==13:
        def paths(t):
            edges=[(0,1,a),(0,2,b),(1,3,t),(2,3,c+12),(2,1,d)]
            dist=[0,999,999,999]
            for _ in range(4):
                for u,v,w in edges: dist[v]=min(dist[v],dist[u]+w)
            return item('paths',f'A directed network has only these arcs with costs. A to B costs {a}, A to C costs {b}, B to D costs {t}, C to D costs {c+12}, and C to B costs {d}. Cheapest total cost from A to D:',min(a+t,b+c+12,b+d+t),dist[3])
        return paths
    if i==14:
        v=r.sample(range(1,20),6)
        def stack(t):
            s=v.copy()
            for _ in range(t%6): s.pop()
            return item('stack',f'Push {v} in order onto an empty stack. After {t%6} pops the top value is',s[-1],v[5-t%6])
        return stack
    if i==15:
        names=r.sample("Ada Ravi Kim Ben Maria Arun Mei Isha Omar Zoe".split(),4)
        u,v,w,h=names
        return lambda t:item("ordering",f"{u} finished {a} places after {v}. {w} finished {b} places before {v}. {h} finished {t} places after {u}. The difference in places between {w} and {h} is",a+b+t,(40+a+t)-(40-b))
    if i==16: return lambda t:item('sets',f'Of {a+b+30} members, {a+10} sing, {b+10} dance and {t} do both. Members doing neither:',10+t,len(set(range(a+b+30))-set(range(a+10))-set(range(a+10-t,a+b+20-t)))) if t<=min(a,b)+10 else None
    if i==17:
        def count(t):
            nums=list(range(a,a+t))
            return item('parity',f'How many integers from {a} through {a+t-1} inclusive are even? Answer:',sum(n%2==0 for n in nums),(a+t-1)//2-(a-1)//2)
        return count
    if i==18: return lambda t:item('wave',f'A wave has frequency {a} Hz and wavelength {t} metres. Wave speed in metres per second:',a*t,Q(t,Q(1,a)))
    if i==19: return lambda t:item('circuit',f'A {a} ohm resistor and a {b} ohm resistor in series have a combined voltage of {(a+b)*t} volts. Current in amperes:',t,next(k for k in range(50) if k*a+k*b==(a+b)*t))
    if i==20: return lambda t:item('energy',f'A closed system absorbs {a+t} joules of heat and does {a} joules of work. Increase in internal energy in joules:',t,(a+t)-a)
    if i==21:
        def perm(t):
            w=t%9+1
            return item('grid',f'From ({a},{b}) to ({a+2},{b+w}), moving one unit east or north per step, the number of different paths is:',math.comb(w+2,2),sum(1 for _ in itertools.combinations(range(w+2),2)))
        return perm
    if i==22:
        def clock(t):
            h=(a*t+b)%24
            return item('clock',f'Starting at {b}:00 on a 24 hour clock, advance {a} hours each round for {t} rounds. Final hour as an integer:',h,sum([b]+[a]*t)%24)
        return clock
    if i==23:
        def pipes(t):
            return item('batches',f'A tray holds {a} parts. Each of {b} labs sends {t} parts. If parts can be mixed, the fewest trays needed is',(b*t+a-1)//a,next(k for k in range(b*t+1) if k*a>=b*t))
        return pipes
    if i==24:
        def code(t):
            u=t%15
            return item('bits',f'A register starts at {a}. Apply bitwise XOR with {u}, then add {b}. Final decimal value:',(a^u)+b,b+sum(2**j for j in range(4) if (a>>j)%2!=(u>>j)%2))
        return code

def questions(clean):
    rng=random.Random(61403)
    seen=set()
    domains=['math']*5+["advanced"]*3+['robotics']*3+['algorithms']*3+['logic']*3+['science']*3+["transfer"]*5
    # One further transfer family uses two independent residues.
    for idx,domain in enumerate(domains):
        i=idx if idx<6 else idx+1
        n=0
        for attempt in range(2000):
            if i==25:
                p,q=rng.sample([3,5,7,11,13],2)
                def gen(t):
                    m=t%(p*q)
                    keys=[k for k in range(p*q) if k%p==m%p and k%q==m%q]
                    assert keys==[m]
                    return 'residue_pair',f'The smallest nonnegative integer leaving remainders {m%p} and {m%q} when divided by {p} and {q} respectively is',m
            else: gen=family(i,rng)
            rows={}
            for t in rng.sample(range(1,36),35):
                row=gen(t)
                if not row: continue
                tag,prompt,key=row
                if not 0<=key<=99 or prompt in seen or key in rows or not clean(prompt,key): continue
                rows[key]=prompt
                if len(rows)==4: break
            if len(rows)<4 or len(set(rows.values()))!=4: continue
            opts=sorted(rows)
            rng.shuffle(opts)
            for key,prompt in rows.items():
                seen.add(prompt)
                yield dict(domain=domain,method=tag,block=idx*25+n,prompt=prompt,answer=key,choices=opts)
            n+=1
            if n==25: break
        print("validated task",i,n,flush=True)
        assert n==25,(i,n)
