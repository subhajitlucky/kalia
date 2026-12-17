"""Exact advanced mathematics exercises. The caller supplies a seeded Random."""
from fractions import Fraction as Q
from itertools import combinations
from math import comb, gcd


def _verify(ok, name):
    if not ok:
        raise ArithmeticError(name)


def _signed(r):
    return r.choice((-1, 1)) * r.randint(1, 12)


def _smith(r):
    # Unimodular column additions followed by unimodular row additions.
    s = r.randint(2, 15)
    t = s * r.randint(2, 10)
    u = t * r.randint(2, 9)
    a, b, c, d = (_signed(r) for _ in range(4))
    cols = [(s, c*s, 0), (a*s, t+c*a*s, d*t), (0, b*t, u+d*b*t)]
    rows = list(zip(*cols))
    pairs = list(combinations(range(3), 2))
    minors = [abs(rows[i][k]*rows[j][l] - rows[j][k]*rows[i][l])
              for i, j in pairs for k, l in pairs]
    x, y, z = rows
    D = abs(sum(x[i]*(y[(i+1)%3]*z[(i+2)%3] - y[(i+2)%3]*z[(i+1)%3])
                for i in range(3)))
    g = gcd(*(v for row in rows for v in row))
    h = gcd(*minors)
    _verify((g, h, D) == (s, s*t, s*t*u), 'smith')
    return (
        f'Let M have integer rows {x}, {y} and {z}. Find the invariant factors and order of the abelian group Z³/MZ³.',
        [f'The determinant has absolute value {D}, so the quotient is finite and its order is {D}.',
         f'Unimodular row and column operations preserve the gcd of the minors of each size. For size one the gcd of all entries is {g}.',
         f'Take row pairs and column pairs in lexicographic order, with the row pair fixed first. The absolute two by two minors are {minors}. Their gcd is {h}.',
         f'On a Smith diagonal each determinantal gcd is the product of the first invariant factors. Taking successive ratios gives {g}, {h}/{g} = {t}, and {D}/{h} = {u}.',
         f'Thus the group is a direct sum of cyclic groups of orders {s}, {t} and {u}. Each order divides the next.'],
        'smith_invariants')


def _quadratic_field(r):
    p = r.choice((7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47))
    d = r.choice(sorted(set(range(1, p)) - {i*i % p for i in range(p)}))
    a, b, n = r.randrange(1, p), r.randrange(1, p), r.randint(4, 11)
    tr, norm = (2*a) % p, (a*a-d*b*b) % p
    traces = [2, tr]
    for i in range(2, n+1):
        traces.append((tr*traces[-1] - norm*traces[-2]) % p)
    N = pow(norm, n, p)
    # Independently expand the actual element by the binomial formula.
    v = [0, 0]
    for i in range(n+1):
        v[i % 2] += comb(n, i)*a**(n-i)*b**i*d**(i//2)
    x, y = (t % p for t in v)
    _verify(pow(d, (p-1)//2, p) == p-1 and (2*x) % p == traces[n]
            and (x*x-d*y*y) % p == N != 0, 'field')
    return (
        f'In the quadratic extension of F_{p} defined by w² = {d}, put z = {a} + {b}w. Find the field trace and norm of z^{n} down to F_{p}. Give least nonnegative residues.',
        [f'Euler’s criterion gives {d}^{(p-1)//2} ≡ {p-1} modulo {p}. Thus {d} is a nonsquare and the nonidentity conjugation sends w to −w.',
         f'Adding z and its conjugate gives trace T = {tr} modulo {p}. Multiplying them gives norm N = {a}² − {d} × {b}² ≡ {norm} modulo {p}.',
         'Both conjugates satisfy X² − TX + N = 0. Multiply this equation by X^(j−2) and sum over the two conjugates to obtain the power trace recurrence.',
         f'Starting at S(0) = 2 and S(1) = {tr}, use S(j) = {tr}S(j−1) − {norm}S(j−2) in the base field. The residues through j = {n} are {traces}.',
         f'The trace is {traces[n]}. Multiplicativity gives norm {norm}^{n} ≡ {N} modulo {p}.'],
        'quadratic_field_trace')


def _hilbert(r):
    a, b, c, d, e, f = [r.randint(1, 7) for _ in range(6)]
    generators = [(a,b,0), (0,c,d), (e,0,f)]
    n = r.randint(max(a+b,c+d,e+f), 22)
    def count(v):
        m = n-sum(v)
        return comb(m+2, 2) if m >= 0 else 0
    def lcm(parts):
        return tuple(map(max, zip(*parts)))
    single = [count(g) for g in generators]
    pair = [count(lcm(ab)) for ab in combinations(generators, 2)]
    triple = count(lcm(generators))
    total = comb(n+2, 2)
    result = total-sum(single)+sum(pair)-triple
    direct = sum(1 for x in range(n+1) for y in range(n-x+1)
                 if not ((x >= a and y >= b) or (y >= c and n-x-y >= d)
                         or (x >= e and n-x-y >= f)))
    _verify(result == direct and result >= 3, 'hilbert')
    return (
        f'Over any field k, give k[x,y,z] its standard grading. For I = (x^{a}y^{b}, y^{c}z^{d}, x^{e}z^{f}), compute the dimension of the degree {n} part of k[x,y,z]/I.',
        [f'Monomials outside the ideal give a basis. Before imposing the ideal there are C({n+2}, 2) = {total} monomials of total degree {n}.',
         f'A fixed monomial of degree j divides C({n+2} − j, 2) of them when j ≤ {n}, and none otherwise. The three individual counts are {single}.',
         f'For each pair take the coordinatewise maximum of its exponent vectors to form the least common multiple. The pairwise intersection counts, in order (1,2), (1,3), (2,3), are {pair}.',
         f'The least common multiple of all three has exponent vector {lcm(generators)}, giving {triple} common multiples of degree {n}.',
         f'By inclusion and exclusion the required dimension is {total} − {sum(single)} + {sum(pair)} − {triple} = {result}.'],
        'graded_monomial_quotient')


def _trees(r):
    m, n = r.randint(2, 7), r.randint(2, 7)
    a, b, c = [r.randint(1, 17) for _ in range(3)]
    M = m+n
    A, B, C = m*a+n*c, n*b+m*c, M*c
    answer = c*A**(m-1)*B**(n-1)
    # A Laplacian cofactor is positive definite. Eliminate without pivoting.
    L = [[(A-a if i < m else B-b) if i == j else
          (-a if max(i,j) < m else -b if min(i,j) >= m else -c)
          for j in range(M-1)] for i in range(M-1)]
    previous = 1
    for k in range(M-2):
        for i in range(k+1, M-1):
            for j in range(k+1, M-1):
                L[i][j], rem = divmod(L[k][k]*L[i][j] - L[i][k]*L[k][j], previous)
                _verify(rem == 0, 'fraction-free elimination')
        previous = L[k][k]
    _verify(L[-1][-1] == answer, 'tree sum')
    return (
        f'A complete undirected graph has two blocks of sizes {m} and {n}. Edge weights are {a} inside the first block, {b} inside the second and {c} across blocks. Sum the products of edge weights over all spanning trees.',
        [f'Use the weighted Laplacian. Vectors supported on the first block with coordinate sum zero form a space of dimension {m-1}. The Laplacian acts there by {m} × {a} + {n} × {c} = {A}.',
         f'The corresponding space on the second block has dimension {n-1} and eigenvalue {n} × {b} + {m} × {c} = {B}.',
         f'On blockwise constant vectors, internal edges contribute zero. The resulting two by two matrix has row sums zero and trace {m+n} × {c} = {C}, giving eigenvalues 0 and {C}.',
         f'The matrix tree theorem divides the product of nonzero eigenvalues by the number of vertices. The weighted sum is {A}^{m-1} × {B}^{n-1} × {C} / {M} = {answer}.'],
        'spectral_tree_sum')


def _green(r):
    L = r.randint(7, 28)
    x, y = sorted(r.sample(range(1, L), 2))
    a, b = _signed(r), _signed(r)
    s = Q(a*(L-x)+b*(L-y), L)
    t, u = s-a, s-a-b
    X, Y = x*s, x*s+(y-x)*t
    energy = x*s*s+(y-x)*t*t+(L-y)*u*u
    _verify(Y+(L-y)*u == 0 and energy == a*X+b*Y and
            X == Q(x*(a*(L-x)+b*(L-y)),L) and Y == Q((a*x+b*y)*(L-y),L), 'green')
    return (
        f'On (0, {L}), solve −v″ = ({a})δ_{x} + ({b})δ_{y} weakly with zero boundary values, where δ denotes a point mass. Give the interval slopes and the integral of |v′|².',
        [f'The continuous solution is affine between point masses. Integrating the equation across each point gives a slope change of {-a} at {x} and {-b} at {y}, measured from left to right.',
         f'If s is the initial slope, the right endpoint condition reads {L}s − ({a})({L-x}) − ({b})({L-y}) = 0. Thus s = {s}.',
         f'From left to right the slopes are {s}, {t} and {u}. Starting at zero gives v({x}) = {X} and v({y}) = {Y}.',
         f'Squaring the slopes and weighting by interval lengths gives {x}({s})² + {y-x}({t})² + {L-y}({u})² = {energy}.',
         f'Testing the weak equation against v confirms this value from ({a})({X}) + ({b})({Y}) = {energy}.'],
        'weak_dirichlet_point_sources')


def _fourier(r):
    p, q, s = sorted(r.sample(range(1, 16), 3))
    a, b, c, d = [_signed(r) for _ in range(4)]
    k = r.randint(1, 4)
    pieces = [a*a*p**(2*k), (b*b+c*c)*q**(2*k), d*d*s**(2*k)]
    answer = Q(sum(pieces), 2)
    # Complex Fourier coefficients times two. Multiplication by i*m is exact.
    coeffs = {p:(a,0), q:(b,-c), s:(0,-d)}
    coeffs.update({-i:(x,-y) for i,(x,y) in list(coeffs.items())})
    for _ in range(k):
        coeffs = {i:(-i*y,i*x) for i,(x,y) in coeffs.items()}
    direct = sum(x*coeffs[-i][0]-y*coeffs[-i][1] for i,(x,y) in coeffs.items())
    _verify(Q(direct,4)==answer, 'fourier')
    return (
        f'For f(x) = ({a})cos({p}x) + ({b})cos({q}x) + ({c})sin({q}x) + ({d})sin({s}x), find the mean square of the derivative of order {k} over [0, 2π].',
        [f'At frequency j, differentiation rotates the sine and cosine coefficients by a quarter turn and multiplies their length by j. After {k} derivatives their squared length acquires a factor j^{2*k}.',
         f'At frequency {q}, combine both coefficients before summing. Their original squared length is ({b})² + ({c})² = {b*b+c*c}.',
         f'For frequencies {p}, {q} and {s}, the squared lengths after differentiation are {pieces}, respectively.',
         f'Distinct modes are orthogonal and each sine or cosine has mean square 1/2. Parseval’s identity therefore gives {sum(pieces)}/2 = {answer}.'],
        'fourier_derivative_energy')


def _gaussian(r):
    a, b, c = [r.randint(1, 9) for _ in range(3)]
    u, v, w = [_signed(r) for _ in range(3)]
    # X = U + uW, Y = V + vW, Z = W with independent noises.
    A, B, C = a+u*u*c, b+v*v*c, u*v*c
    H, K = u*c, v*c
    m1, m2 = r.randint(-13,13), r.randint(-13,13)
    mean = Q(H*m1,a)+Q(K*m2,b)
    precision = 1+Q(H*u,a)+Q(K*v,b)
    var = c/precision
    mu = mean/precision
    D = A*B-C*C
    _verify(D > 0 and var == c-Q(H*H*B-2*H*K*C+K*K*A,D) and
            mu == Q((H*B-K*C)*m1+(K*A-H*C)*m2,D), 'gaussian')
    return (
        f'Let U, V, W be independent centered normal variables with variances {a}, {b}, {c}, respectively. Observe X = U + ({u})W and Y = V + ({v})W. Find the conditional mean and variance of W given X = {m1} and Y = {m2}.',
        [f'For W = z, the two observation errors must be {m1} − ({u})z and {m2} − ({v})z. Conditional independence lets us multiply the two likelihoods by the prior density.',
         f'In minus twice the log density, the coefficient of z² is 1/{c} + ({u})²/{a} + ({v})²/{b} = {1/var}.',
         f'The coefficient of z is −2 times [({u})({m1})/{a} + ({v})({m2})/{b}]. The bracket equals {mu/var}.',
         f'Completing the square gives a normal conditional distribution. Divide the bracket by the quadratic coefficient for mean {mu}, and invert the quadratic coefficient for variance {var}.'],
        'gaussian_precision')


def _ruin(r):
    n=r.randint(5, 17)
    i=r.randint(1,n-1)
    p=Q(r.randint(1,22),r.randint(23,42))
    if p == Q(1,2):
        return None
    q=1-p
    t=q/p
    ans=(1-t**i)/(1-t**n)
    # Solve the same tridiagonal Dirichlet problem by forward elimination.
    alpha, beta = [Q(0)], [Q(0)]
    for j in range(1,n):
        denom=1-q*alpha[-1]
        alpha.append(p/denom)
        beta.append(q*beta[-1]/denom)
    h=Q(1)
    for j in range(n-1,i-1,-1):
        h=alpha[j]*h+beta[j]
    _verify(0 < ans == h < 1,'ruin')
    return (
        f'A random walk starts at {i} and independently steps up one with probability {p}, down one otherwise. What is the probability it reaches {n} before zero?',
        [f'Put r = ({q})/({p}) = {t}. For a current state x, the conditional mean of r raised to the next state is r^x times [({p})r + ({q})/r], which equals r^x.',
         f'Stop at the first boundary hit. In each independent block of {n} moves, an all-upward block has positive probability and forces absorption if the walk is still inside. Thus absorption occurs almost surely. The stopped martingale is bounded.',
         f'Let h be the upper hitting probability. Optional stopping gives r^{i} = (1 − h) + h r^{n}, because the lower boundary contributes r^0 = 1.',
         f'Since r differs from one, solving yields h = (1 − ({t})^{i})/(1 − ({t})^{n}) = {ans}.'],
        'optional_stopping')


def _bracelets(r):
    n=r.randint(7, 30)
    q=r.randint(2, 39)
    k=r.randint(1,n-1)
    # Red is distinguished, q other colors. The coefficient of x^k in
    # (q+x)^s (q+x^d)^c counts the fixed colorings.
    def count(s,d,c):
        return sum(comb(s,j)*comb(c,(k-j)//d)*q**(s-j+c-(k-j)//d)
                   for j in range(min(s,k)+1) if (k-j)%d==0 and (k-j)//d<=c)
    rot=sum(count(0,n//gcd(n,i),gcd(n,i)) for i in range(n))
    if n%2:
        x=count(1,2,(n-1)//2)
        ref=n*x
        note=f'Each reflection fixes one position and swaps the rest in pairs. Its count is {x}, contributing {ref} over all reflections.'
    else:
        x,y=count(2,2,n//2-1), count(0,2,n//2)
        ref=(x+y)*n//2
        note=f'Half the reflections fix two positions and half fix none. The remaining positions pair up. The two counts are {x} and {y}, giving {ref} in total.'
    # Independently recover cycle lengths of each permutation and expand.
    total=0
    for sign in (1,-1):
        for i in range(n):
            used=set()
            poly=[1]+[0]*k
            for start in range(n):
                if start in used:
                    continue
                j=start
                d=0
                while j not in used:
                    used.add(j)
                    j=(sign*j+i)%n
                    d+=1
                poly=[q*z+(poly[h-d] if h>=d else 0) for h,z in enumerate(poly)]
            total+=poly[k]
    _verify(total==rot+ref and total%(2*n)==0,'bracelets')
    return (
        f'Count bracelets with {n} beads up to rotations and reflections. Exactly {k} beads are red and every other bead may independently use any of {q} other colors.',
        [f'Burnside’s lemma counts orbits by averaging fixed colorings. A cycle of length d must be monochromatic. Its generating factor is {q} + x^d, with x recording red beads.',
         f'For a rotation by j places let g = gcd({n}, j). It has g cycles of length {n}/g. Sum the coefficients of x^{k} in ({q} + x^({n}/g))^g for j from zero through {n-1}. This gives {rot}.',
         note,
         f'There are {2*n} symmetries. The orbit count is ({rot} + {ref})/{2*n} = {total//(2*n)}.'],
        'dihedral_orbits')


def _mobius(r):
    a,b,c,d=[_signed(r) for _ in range(4)]
    det=a*d-b*c
    if not det:
        return None
    if det<0:
        a,b=-a,-b
        det=-det
    x,y=sorted(r.sample(range(-14,15),2))
    h,k=c*x+d,c*y+d
    if h*k==0:
        return None
    X,Y=Q(a*x+b,h),Q(a*y+b,k)
    center, radius=(X+Y)/2, abs(X-Y)/2
    # Transform the apex as a second check on the circle.
    m,t=Q(x+y,2),Q(y-x,2)
    den=(c*m+d)**2+(c*t)**2
    re=((a*m+b)*(c*m+d)+a*c*t*t)/den
    im=det*t/den
    _verify(im>0 and (re-center)**2+im**2==radius**2 and
            radius==Q(det*(y-x),2*abs(h*k)), 'mobius')
    return (
        f'In the upper half-plane model take the geodesic with ideal endpoints {x} and {y}. Find its image under z ↦ [({a})z + ({b})]/[({c})z + ({d})], specifying the Euclidean center and radius.',
        [f'The real coefficient matrix has determinant ({a})({d}) − ({b})({c}) = {det} > 0, so this Möbius map preserves the upper half-plane and its geodesics.',
         f'The endpoint denominators are {h} and {k}. Both are nonzero, so the image endpoints are finite and equal to {X} and {Y}, respectively.',
         f'The image is a semicircle perpendicular to the real axis. Its center is the real midpoint [({X}) + ({Y})]/2 = {center}.',
         f'Half the absolute endpoint difference gives radius {radius}. The image consists of the upper arc of this circle.'],
        'mobius_geodesic')


_METHODS = (_smith, _quadratic_field, _hilbert, _trees, _green, _fourier,
            _gaussian, _ruin, _bracelets, _mobius)


def generate(rng):
    return rng.choice(_METHODS)(rng)
