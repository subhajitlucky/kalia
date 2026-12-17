"""Step 5D. Procedural exact arithmetic with no teacher or model dependency."""
from fractions import Fraction as F
from math import comb, gcd, prod, factorial
from collections import Counter
from pathlib import Path
import hashlib, json, random, re, sys
import numpy as np
import tiktoken

inp=Path('/kaggle/input')
if not inp.is_dir() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
def check(ok,msg='invariant failed'):
    if not ok:
        raise ValueError(msg)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def poly(a):
    terms=[]
    for i,v in reversed(list(enumerate(a))):
        if not v:
            continue
        c=str(abs(v))
        if i and '/' in c:
            c='('+c+')'
        if i and abs(v)==1:
            c=''
        terms.append((' - ' if v<0 else ' + ')+c+('x' if i else '')+(f'^{i}' if i>1 else ''))
    return ''.join(terms).strip().removeprefix('+ ').replace('- ','-',1) if terms and terms[0][1]=='-' else ''.join(terms).strip().removeprefix('+ ') or '0'
def val(a,x):
    return sum(c*x**i for i,c in enumerate(a))
def derivative(a):
    return [i*x for i,x in enumerate(a) if i]
def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))
def vec(v):
    return '('+', '.join(map(str,v))+')'
def sign(x):
    return f'+ {x}' if x>=0 else f'- {-x}'
def det(a,b,c,d):
    return a*d-b*c
def checkpoly(a):
    # Parse the displayed polynomial independently and recover every coefficient.
    s=re.sub(r'\((\d+/\d+)\)(?=x)',r'\1',poly(a).replace(' ',''))
    check(not re.search(r'/\d+x',poly(a)),'ambiguous fraction')
    terms=re.findall(r'[+-]?[^+-]+',s)
    check(''.join(terms)==s)
    result={}
    for t in terms:
        c,x,k=t.partition('x')
        i=int(k[1:]) if k else int(bool(x))
        result[i]=F(c+'1' if c in ('','+','-') else c)
    check(all(result.get(i,0)==v for i,v in enumerate(a)) and max(result)<len(a))
    return poly(a)
def make(kind,r):
    ri=r.randint
    nz=lambda:r.choice([-1,1])*ri(1,19)
    degree=ri(3,7)
    p=[nz() for _ in range(degree+1)]
    a,b,c,d=p[:4]
    steps=[]
    add=steps.append
    if kind=='definite_integral':
        l=ri(-5,1)
        u=l+ri(1,7)
        q=[0]+[F(x,i+1) for i,x in enumerate(p)]
        lo,hi=val(q,l),val(q,u)
        ans=hi-lo
        check(derivative(q)==p)
        # Integrate after translating the interval to start at zero.
        check(ans==sum(F(p[i]*comb(i,j)*l**(i-j)*(u-l)**(j+1),j+1) for i in range(len(p)) for j in range(i+1)))
        task=f'Evaluate the definite integral of {checkpoly(p)} from x = {l} to x = {u}.'
        add('Integrate term by term. Raise each exponent by one and divide the coefficient by the new exponent.')
        add(f'Taking the integration constant to be zero gives F(x) = {checkpoly(q)}.')
        add(f'The endpoint values are F({u}) = {hi} and F({l}) = {lo}.')
        add(f'Subtract the lower value from the upper one. The integral is {hi} - ({lo}) = {ans}.')
    elif kind=='exponential_integral':
        k=nz()
        q=[F(0)]*len(p)
        task=f'Find an antiderivative of exp({k}x) times P(x), where P(x) = {checkpoly(p)}.'
        add(f'Try exp({k}x) times a polynomial Q. By the product rule we need Q′(x) + ({k})Q(x) = P(x).')
        for j in reversed(range(len(p))):
            incoming=(j+1)*q[j+1] if j<degree else 0
            q[j]=F(p[j]-incoming,k)
            add(f'At degree {j}, the derivative contributes {incoming}. The required coefficient of Q is ({p[j]} - ({incoming}))/({k}) = {q[j]}.')
        check([k*y+z for y,z in zip(q,derivative(q)+[0])]==p)
        add(f'Therefore exp({k}x) times ({checkpoly(q)}) differentiates to the given function.')
    elif kind=='taylor':
        x=ri(-5,5)
        k=ri(2,degree-1)
        task=f'Find the coefficient of h^{k} in P({x} + h) for P(x) = {checkpoly(p)}.'
        add(f'Only terms of degree at least {k} can supply {k} factors of h. Apply the binomial theorem to each of them.')
        values=[]
        for i in range(k,degree+1):
            t=p[i]*comb(i,k)*x**(i-k)
            values.append(t)
            factor=f'({x})^{i-k}' if i>k else '1'
            add(f'Degree {i} contributes ({p[i]}) × {comb(i,k)} × {factor} = {t}.')
        q=p
        for _ in range(k):
            q=derivative(q)
        check(sum(values)*factorial(k)==val(q,x))
        add(f'The contributions sum to {sum(values)}. As a check, the derivative of order {k} at {x} is {val(q,x)}, which gives the same coefficient after division by {factorial(k)}.')
    elif kind=='polynomial_division':
        z=nz()
        factor=poly([-z,1])
        task=f'Divide {checkpoly(p)} by {factor}. Find both quotient and remainder.'
        q=[p[-1]]
        add(f'The divisor is monic with root {z}. Start the quotient with leading coefficient {q[0]}.')
        for i in reversed(range(1,degree)):
            t=p[i]+z*q[0]
            add(f'For the coefficient of degree {i-1} in the quotient, combine {p[i]} with ({z}) × ({q[0]}) to get {t}.')
            q.insert(0,t)
        rem=p[0]+q[0]*z
        check(rem==val(p,z) and [rem-z*q[0]]+[q[i-1]-z*q[i] for i in range(1,degree)]+[q[-1]]==p)
        add(f'The last update gives the remainder {p[0]} + ({z}) × ({q[0]}) = {rem}.')
        add(f'The quotient is {checkpoly(q)}. Substitution of {z} into the original polynomial confirms the remainder {rem}.')
    elif kind=='interpolation':
        xs=sorted(r.sample(range(-8,9),3))
        x=r.choice([i for i in range(-9,10) if i not in xs])
        ys=[val(p[:3],i) for i in xs]
        task='A polynomial P of degree at most two passes through '+', '.join(vec(z) for z in zip(xs,ys))+f'. Determine P({x}).'
        add('Use Lagrange interpolation. Each basis polynomial is one at its own node and vanishes at the two other nodes.')
        terms=[]
        for i,y in zip(xs,ys):
            j,k=[v for v in xs if v!=i]
            wt=F((x-j)*(x-k),(i-j)*(i-k))
            terms.append(y*wt)
            add(f'At node {i}, the weight is [({x} - ({j}))({x} - ({k}))]/[({i} - ({j}))({i} - ({k}))] = {wt}. Its contribution is ({y}) × ({wt}) = {y*wt}.')
        check(sum(terms)==val(p[:3],x))
        add(f'Summing the three contributions gives P({x}) = {sum(terms)}.')
    elif kind=='linear_system':
        delta=det(a,b,c,d)
        if not delta: return
        e,f=nz(),nz()
        x,y=F(e*d-b*f,delta),F(a*f-e*c,delta)
        check(a*x+b*y==e and c*x+d*y==f)
        task=f'Solve {a}x {sign(b)}y = {e} and {c}x {sign(d)}y = {f} over the rationals.'
        task=re.sub(r'(?<!\d)1([xy])',r'\1',task)
        add(f'The determinant is ({a})({d}) - ({b})({c}) = {delta}. It is nonzero, so there is a unique solution.')
        add(f'Multiply the first equation by {d} and subtract {b} times the second. The y terms cancel and {delta}x = {e*d-b*f}.')
        add(f'Multiply the second equation by {a} and subtract {c} times the first. This gives {delta}y = {a*f-c*e}.')
        add(f'Dividing both equations by {delta} yields (x, y) = {vec([x,y])}.')
    elif kind=='projection':
        n=ri(3,6)
        u,v=p[:n], [nz() for _ in p[:n]]
        scale=F(dot(u,v),dot(v,v))
        w=[scale*y for y in v]
        rem=[x-y for x,y in zip(u,w)]
        check(dot(rem,v)==0 and dot(u,u)==dot(w,w)+dot(rem,rem))
        task=f'Find the closest point to u = {vec(u)} on the line spanned by v = {vec(v)} in Euclidean space.'
        add('Write a point on the line as t v. At the minimum the error u − t v is perpendicular to v.')
        add(f'The inner products are u · v = {dot(u,v)} and v · v = {dot(v,v)}. The latter is positive, so the squared distance is strictly convex in t.')
        add(f'Solving (u − t v) · v = 0 gives t = {scale}. The closest point is {vec(w)}.')
        add(f'The residual {vec(rem)} has dot product zero with v, as required.')
    elif kind=='matrix_power':
        if a==d: return
        n=ri(3,11)
        task=f'Compute the power A^{n} of the matrix with rows ({a}, {b}) and (0, {d}).'
        add(f'Upper triangular matrices stay upper triangular under multiplication. The diagonal entries become ({a})^{n} = {a**n} and ({d})^{n} = {d**n}.')
        add(f'Let u(k) be the upper right entry of A^k. Multiplying by A on the right gives u(k+1) = ({b})({a})^k + ({d})u(k), with u(1) = {b}.')
        t=sum(a**j*d**(n-1-j) for j in range(n))
        check(t*(a-d)==a**n-d**n)
        m=np.array([[a,b],[0,d]],dtype=object)
        check(np.linalg.matrix_power(m,n).tolist()==[[a**n,b*t],[0,d**n]])
        add(f'Unrolling gives {b} times a geometric sum. Since {a} and {d} differ, that sum is [({a})^{n} − ({d})^{n}]/[{a} − ({d})] = {t}.')
        add(f'The resulting rows are ({a**n}, {b*t}) and (0, {d**n}).')
    elif kind=='recurrence':
        if a==b: return
        x0=c+d
        x1=a*c+b*d
        n=ri(5,13)
        task=f'Given u(0) = {x0}, u(1) = {x1} and u(k+2) = {a+b}u(k+1) {sign(-a*b)}u(k) for k ≥ 0, find u({n}).'
        add(f'The characteristic polynomial is {checkpoly([a*b,-a-b,1])}. Its distinct roots are {a} and {b}.')
        add(f'Write u(k) = C({a})^k + D({b})^k. The initial values give C + D = {x0} and ({a})C + ({b})D = {x1}.')
        add(f'Subtract {b} times the first equation from the second. This gives {a-b}C = {x1-b*x0}, so C = {c} and D = {d}.')
        seq=[x0,x1]
        for i in range(2,n+1):
            seq.append((a+b)*seq[-1]-a*b*seq[-2])
            check(seq[-1]==c*a**i+d*b**i)
        add(f'Evaluating the two terms gives u({n}) = {c*a**n} + ({d*b**n}) = {seq[-1]}.')
    elif kind=='congruence':
        m=ri(30,900)
        a=ri(2,m-1)
        g=gcd(a,m)
        if g==1 or g>8: return
        b=ri(1,m//g-1)*g
        h=m//g
        inv=pow(a//g,-1,h)
        x=inv*(b//g)%h
        sols=[x+j*h for j in range(g)]
        check(sols==[i for i in range(m) if (a*i-b)%m==0])
        task=f'Solve {a}x ≡ {b} modulo {m}. Give all residues from 0 through {m-1}.'
        add(f'The greatest common divisor of {a} and {m} is {g}, which divides {b}. Divide the coefficient, right side and modulus by this divisor.')
        add(f'The reduced equation is {a//g}x ≡ {b//g} modulo {h}. Since {a//g} × {inv} = {(a//g)*inv} leaves remainder 1, multiply by {inv}.')
        add(f'This gives x ≡ {x} modulo {h}. There are {g} lifts modulo {m}, spaced {h} apart.')
        add('The solutions in increasing order are '+', '.join(map(str,sols))+'.')
    elif kind=='crt':
        m,n=sorted(r.sample(range(5,125),2))
        if gcd(m,n)!=1: return
        a,b=ri(1,m-1),ri(1,n-1)
        inv=pow(m,-1,n)
        t=(b-a)*inv%n
        x=a+m*t
        check(x%m==a and x%n==b and 0<=x<m*n and x==(a*n*pow(n,-1,m)+b*m*inv)%(m*n))
        task=f'Find the least nonnegative integer x with remainders {a} modulo {m} and {b} modulo {n}.'
        add(f'The first condition gives x = {a} + {m}t for some integer t.')
        add(f'Substituting in the second condition gives {m}t ≡ {b-a} modulo {n}.')
        add(f'The moduli are coprime. Because {m} × {inv} = {m*inv} leaves remainder 1 modulo {n}, we get t ≡ {t} modulo {n}.')
        add(f'Choose t = {t}. Then x = {x}, which lies between 0 and {m*n-1}. All other solutions differ from it by multiples of {m*n}.')
    elif kind=='modular_power':
        m=ri(31,800)
        a=ri(2,m-1)
        n=ri(17,255)
        task=f'Compute the remainder of {a}^{n} upon division by {m} using repeated squaring.'
        bits=[2**j for j in range(n.bit_length()) if n>>j&1]
        add(f'Write {n} as the sum '+' + '.join(map(str,bits))+'. Compute the powers of two in the exponent by squaring and reducing after each step.')
        t=a
        factors=[a] if n%2 else []
        for j in range(1,n.bit_length()):
            u=t*t%m
            check(u==pow(a,2**j,m))
            add(f'Exponent {2**j}: {t}² = {t*t} = {t*t//m} × {m} + {u}.')
            t=u
            if 2**j in bits:
                factors.append(u)
        check(prod(factors)%m==pow(a,n,m))
        add('Use only the selected residues. The product '+' × '.join(map(str,factors))+f' has remainder {prod(factors)%m} modulo {m}.')
    elif kind=='sampling':
        red,blue=ri(12,49),ri(12,49)
        n=ri(4,11)
        k=ri(1,n-1)
        task=f'An urn contains {red} red and {blue} blue balls. Draw {n} uniformly without replacement. What is the probability of exactly {k} red balls?'
        total=comb(red+blue,n)
        fav=comb(red,k)*comb(blue,n-k)
        ans=F(fav,total)
        dist=[F(1)]
        for t in range(n):
            nxt=[F(0)]*(t+2)
            for i,y in enumerate(dist):
                nxt[i+1]+=y*F(red-i,red+blue-t)
                nxt[i]+=y*F(blue-t+i,red+blue-t)
            dist=nxt
        check(sum(dist)==1 and dist[k]==ans)
        add(f'Ignore the order of the draws. All subsets of size {n} from {red+blue} balls are equally likely, so there are {total} outcomes.')
        add(f'Choose {k} of the {red} red balls in {comb(red,k)} ways and {n-k} of the {blue} blue balls in {comb(blue,n-k)} ways.')
        add(f'Each red selection pairs with every blue selection. This gives {fav} favorable subsets.')
        add(f'Dividing by the total gives {fav}/{total}, which equals {ans}.')
    elif kind=='bayes':
        t,u,v=r.sample(range(2,99),3)
        a,b=F(t,100),F(u,100)
        c=F(v,100)
        den=a*b+(1-a)*c
        ans=a*b/den
        check(ans==F(t*u,t*u+(100-t)*v) and 0<ans<1)
        task=f'A factory sends {t}% of its parts through line A and the rest through B. The rejection rates are {u}% for A and {v}% for B. Given a rejected part chosen uniformly from all rejects, what is the probability it came from A?'
        add(f'For a random part the probability of coming from A and failing inspection is ({a}) × ({b}) = {a*b}.')
        add(f'Line B processes {100-t}% of the parts. Its contribution to the rejection probability is ({1-a}) × ({c}) = {(1-a)*c}.')
        add(f'These cases are disjoint and exhaust all rejects, so their probabilities sum to {den}.')
        add(f'Conditioning on rejection divides the first contribution by that sum. The result is ({a*b}) / ({den}) = {ans}.')
    elif kind=='variance':
        xs=sorted(r.sample(range(-15,21),ri(3,6)))
        weights=[ri(1,15) for _ in xs]
        z=sum(weights)
        mu=F(dot(xs,weights),z)
        s=F(dot([x*x for x in xs],weights),z)
        var=s-mu*mu
        check(var==sum(w*(x-mu)**2 for w,x in zip(weights,xs))/z and var>0)
        task=f'A discrete variable X has values {vec(xs)} with probabilities proportional to {vec(weights)}, respectively. Find its variance.'
        add(f'The weights sum to {z}. Divide each by this sum to obtain probabilities.')
        add(f'The weighted sum of values is {dot(xs,weights)}, giving E[X] = {mu}.')
        add(f'The weighted sum of squared values is {s*z}. Hence E[X²] = {s}.')
        add(f'Expanding the squared deviation gives Var(X) = E[X²] − E[X]² = {s} − ({mu})² = {var}.')
    elif kind=='series':
        n=ri(4,14)
        a,b=sorted(r.sample(range(-35,36),2))
        if not a*b: return
        task=f'Find the coefficient of x^{n} in the formal power series of 1 / [(1 − ({a})x)(1 − ({b})x)] at zero.'
        coeff=sum(a**j*b**(n-j) for j in range(n+1))
        check((a-b)*coeff==a**(n+1)-b**(n+1))
        add(f'Expand both factors as geometric series. The coefficients of degree j are ({a})^j and ({b})^j respectively.')
        add(f'For degree {n}, pair degree j in the first series with degree {n} − j in the second, for j from 0 through {n}.')
        add(f'Multiply this convolution sum by {a} − ({b}). Adjacent terms cancel and only ({a})^{n+1} − ({b})^{n+1} = {(a-b)*coeff} remains.')
        add(f'Divide by {a-b} to obtain the coefficient {coeff}.')
    elif kind=='markov':
        a,b=ri(1,16),ri(1,16)
        p,q=F(a,20),F(b,20)
        init=F(ri(0,20),20)
        n=ri(3,12)
        fixed=q/(p+q)
        ratio=1-p-q
        if not ratio or init==fixed: return
        ans=fixed+(init-fixed)*ratio**n
        x,y=init,1-init
        for _ in range(n):
            x,y=x*(1-p)+y*q,x*p+y*(1-q)
            check(x+y==1 and 0<=x<=1)
        check(x==ans)
        task=f'A two-state Markov chain moves from A to B with probability {p} and from B to A with probability {q} per step. The probability of A at time zero is {init}. Find the probability of A at time {n}.'
        add(f'Let x(k) be the probability of A at time k. Conditioning on the current state gives x(k+1) = ({1-p})x(k) + ({q})(1 − x(k)).')
        add(f'Collect terms to get x(k+1) = ({ratio})x(k) + {q}. The fixed point is ({q})/({p+q}) = {fixed}.')
        add(f'Subtract this fixed point on both sides. Each step multiplies the deviation by {ratio}, starting from {init} − {fixed} = {init-fixed}.')
        add(f'Therefore x({n}) = {fixed} + ({init-fixed})({ratio})^{n} = {ans}.')
    elif kind=='constrained_minimum':
        a,b=ri(2,28),ri(2,28)
        s=nz()
        w=F(c*c,a)+F(d*d,b)
        h=s/w
        x,y=h*c/a,h*d/b
        obj=a*x*x+b*y*y
        check(c*x+d*y==s and obj==s*s/w and a*x*d==b*y*c)
        task=f'Minimize {a}x² + {b}y² over real x and y subject to {c}x {sign(d)}y = {s}. Find the point and the minimum.'
        add(f'The objective has a positive definite diagonal Hessian. A stationary point along the constraint is the unique minimizer.')
        add(f'Equate half the gradient to a multiple h of the constraint normal. This gives {a}x = ({c})h and {b}y = ({d})h.')
        add(f'Substituting into the constraint gives [({c})²/{a} + ({d})²/{b}]h = {s}. The bracket equals {w}, hence h = {h}.')
        add(f'The point is {vec([x,y])}. Multiplying the two stationarity equations by x and y and adding gives the minimum h × ({s}) = {obj}.')
    elif kind=='rank_one':
        z=[ri(1,12) for _ in range(3)]
        u,v=p[:3],[nz() for _ in range(3)]
        weights=[F(x*y,t) for x,y,t in zip(u,v,z)]
        ans=prod(z)*(1+sum(weights))
        m=[[u[i]*v[j]+(z[i] if i==j else 0) for j in range(3)] for i in range(3)]
        brute=sum(m[0][j]*(m[1][(j+1)%3]*m[2][(j+2)%3]-m[1][(j+2)%3]*m[2][(j+1)%3]) for j in range(3))
        check(ans==brute)
        task=f'Let D be diagonal with diagonal {vec(z)}. For column vectors u = {vec(u)} and v = {vec(v)}, evaluate det(D + uvᵀ).'
        add(f'All diagonal entries are nonzero. Factor out D to obtain det(D) times det(I + D⁻¹uvᵀ), with det(D) = {prod(z)}.')
        add(f'The determinant lemma reduces the second determinant to 1 + vᵀD⁻¹u. Division by the diagonal entries gives D⁻¹u = {vec([F(x,t) for x,t in zip(u,z)])}.')
        add(f'The dot product has terms {vec(weights)}, which sum to {sum(weights)}.')
        add(f'The determinant is {prod(z)} × (1 + ({sum(weights)})) = {ans}.')
    elif kind=='linear_ode':
        k=nz()
        q=[F(0)]*len(p)
        for j in reversed(range(len(p))):
            q[j]=F(p[j]-(j+1)*(q[j+1] if j<degree else 0),k)
        s=nz()
        h=s-q[0]
        if not h: return
        check([k*y+z for y,z in zip(q,derivative(q)+[0])]==p and q[0]+h==s)
        task=f'Solve y′ + ({k})y = {checkpoly(p)} with y(0) = {s}.'
        add(f'Try a polynomial Q of degree {degree} for a particular solution. Its leading coefficient is ({p[-1]})/({k}) = {q[-1]}.')
        add(f'If p(j) and q(j) denote coefficients of degree j on the right and in Q, match powers from high to low using q(j) = [p(j) − (j+1)q(j+1)]/({k}).')
        add(f'This gives Q(x) = {checkpoly(q)}. Its derivative is {checkpoly(derivative(q))}, so adding ({k})Q recovers the forcing polynomial.')
        add(f'The homogeneous solution is C exp({-k}x). At zero we need C = {s} − ({q[0]}) = {h}.')
        add(f'Thus y(x) = Q(x) + ({h}) exp({-k}x).')
    elif kind=='conditional_moment':
        a,b=ri(2,30),ri(2,30)
        n=ri(3,33)
        s=ri(1,n-1)
        k=ri(2,5)
        x,y=a+s,b+n-s
        ans=F(prod(range(x,x+k)),prod(range(x+y,x+y+k)))
        beta=lambda i,j:F(factorial(i-1)*factorial(j-1),factorial(i+j-1))
        check(ans==beta(x+k,y)/beta(x,y))
        task=f'A Bernoulli success probability p has a Beta({a}, {b}) prior. Given {s} successes in {n} conditionally independent trials, find the posterior probability that all of the next {k} trials succeed under the same model.'
        add(f'The likelihood is proportional to p^{s}(1 − p)^{n-s}. Adding successes and failures to the two shape parameters gives a Beta({x}, {y}) posterior.')
        add(f'Conditional on p, the required probability is p^{k}. Integrate this power against the posterior density.')
        add(f'The extra power increases the first shape by {k}. The integral equals B({x+k}, {y}) / B({x}, {y}), where B is the beta function.')
        add(f'Cancel factorials to obtain the product of {k} successive integers starting at {x} divided by the corresponding product starting at {x+y}. This is {prod(range(x,x+k))}/{prod(range(x+y,x+y+k))} = {ans}.')
    elif kind=='complex_series':
        a,b=sorted(r.sample(range(-17,18),2))
        if not a*b: return
        n=ri(2,12)
        t=nz()
        # (1+t x)/[(x-a)(x-b)] expanded around zero.
        u,v=F(1+t*a,a-b),F(1+t*b,b-a)
        if not u*v: return
        ans=-u/a**(n+1)-v/b**(n+1)
        seq=[F(1,a*b)]
        seq.append((t+(a+b)*seq[0])/(a*b))
        for j in range(2,n+1):
            seq.append(((a+b)*seq[-1]-seq[-2])/(a*b))
        check(ans==seq[-1] and u+v==t and -b*u-a*v==1)
        task=f'Find the coefficient of x^{n} in the Maclaurin expansion of (1 {sign(t)}x)/[(x − ({a}))(x − ({b}))] and its radius of convergence.'
        add(f'Write the fraction as U/(x − ({a})) + V/(x − ({b})). Multiply by the denominator and substitute the two roots.')
        add(f'At {a} this gives U = {1+t*a}/({a-b}) = {u}. At {b} it gives V = {1+t*b}/({b-a}) = {v}.')
        add(f'For a nonzero root r, the geometric expansion of 1/(x − r) has coefficient −1/r^{n+1} at degree {n}.')
        add(f'The contributions are {-u/a**(n+1)} and {-v/b**(n+1)}. Adding gives {ans}.')
        add(f'Neither pole cancels. The nearest one is at distance min({abs(a)}, {abs(b)}) = {min(abs(a),abs(b))} from zero, which is the radius.')
    elif kind=='least_squares':
        xs=sorted(r.sample(range(-10,11),ri(4,7)))
        ys=[nz() for x in xs]
        n=len(xs)
        sx,sy=sum(xs),sum(ys)
        xx,xy=dot(xs,xs),dot(xs,ys)
        den=n*xx-sx*sx
        m=F(n*xy-sx*sy,den)
        b=(sy-m*sx)/n
        residuals=[y-m*x-b for x,y in zip(xs,ys)]
        check(den>0 and sum(residuals)==dot(xs,residuals)==0)
        task='Fit a line y = mx + b by ordinary least squares to the points '+', '.join(vec(z) for z in zip(xs,ys))+'.'
        add('At a minimum the residuals sum to zero and their inner product with the x values is zero. These are the two normal equations.')
        add(f'Collecting the sums gives ({sx})m + {n}b = {sy} and {xx}m + ({sx})b = {xy}.')
        add(f'Eliminate b by multiplying the second equation by {n} and subtracting {sx} times the first. This gives {den}m = {n*xy-sx*sy}.')
        add(f'The coefficient is positive since the x values vary. The unique fit has slope {m} and intercept ({sy} − ({m})({sx}))/{n} = {b}.')
    elif kind=='residue':
        a,b=sorted(r.sample(range(-9,10),2))
        y=val(p,a)
        dy=val(derivative(p),a)
        ans=F(dy*(a-b)-y,(a-b)**2)
        check(ans==sum(F(v*((i*a**(i-1)*(a-b) if i else 0)-a**i),(a-b)**2) for i,v in enumerate(p)))
        task=f'Find the residue at x = {a} of P(x) / [(x − ({a}))²(x − ({b}))], where P(x) = {checkpoly(p)}.'
        add(f'The function H(x) = P(x)/(x − ({b})) is analytic at {a}. Dividing its Taylor expansion by (x − ({a}))² makes the linear term supply the residue.')
        add(f'Evaluate P({a}) = {y}. Differentiating gives P′(x) = {checkpoly(derivative(p))}, so P′({a}) = {dy}.')
        add(f'The quotient rule gives H′({a}) = [({dy})({a-b}) − ({y})] / ({a-b})².')
        add(f'The numerator is {dy*(a-b)-y} and the denominator is {(a-b)**2}. The residue is {ans}.')
    else:
        raise ValueError(kind)
    return task,steps
