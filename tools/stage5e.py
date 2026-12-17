"""Kalia 5E. Small exact algorithm instances for Kaggle CPU workers.

The solver and its independent check run before any text is returned.
All vertices, character positions and input indices are zero based.
"""
from bisect import bisect_left, bisect_right
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations


def _check(condition, name):
    if not condition:
        raise ValueError("5E reference disagreement in " + name)


def _matrix_chain(r):
    n = r.randint(4, 7)
    dims = [r.randint(2, 26) for _ in range(n + 1)]
    dp = {(i, i): 0 for i in range(n)}
    mid = {}
    trace = []
    for gap in range(1, n):
        for i in range(n - gap):
            j = i + gap
            dp[i, j], mid[i, j] = min(
                (dp[i, k] + dp[k + 1, j] + dims[i]*dims[k + 1]*dims[j + 1], k)
                for k in range(i, j))
        trace.append([dp[i, i + gap] for i in range(n - gap)])

    def order(i, j):
        if i == j:
            return f"A{i}"
        k = mid[i, j]
        return f"({order(i, k)} {order(k + 1, j)})"

    # Independent search: successively contract adjacent matrices.
    @lru_cache(None)
    def contract(d):
        if len(d) == 2:
            return 0
        return min(d[k - 1]*d[k]*d[k + 1] + contract(d[:k] + d[k + 1:])
                   for k in range(1, len(d) - 1))

    for (i, j), cost in dp.items():
        _check(cost == contract(tuple(dims[i:j + 2])), "matrix_chain")
        if i < j:
            k = mid[i, j]
            _check(i <= k < j and cost == dp[i,k] + dp[k+1,j] + dims[i]*dims[k+1]*dims[j+1],
                   "matrix_chain split")
    roots = [dp[0, k] + dp[k + 1, n - 1] + dims[0]*dims[k + 1]*dims[-1]
             for k in range(n - 1)]
    task = (f"Given dimensions d = {dims}, matrix Ai has d[i] rows and d[i+1] columns "
            f"for i from 0 to {n-1}. Minimize scalar multiplications for the ordered product "
            "using ordinary matrix multiplication. Give one optimal parenthesization.")
    return task, [
        "Let C(i,j) be the minimum cost on the inclusive interval. Set C(i,i) = 0. "
        "The last multiplication must split the chain after some k with i ≤ k < j.",
        "For each k add C(i,k), C(k+1,j) and d[i] × d[k+1] × d[j+1]. "
        "Store the smallest sum and its split, breaking ties toward smaller k.",
        f"Fill by increasing length. The rows below start at length 2 and list costs "
        f"in order of increasing start index. They are {trace}.",
        f"For the full chain the split costs are {roots}. Split after A{mid[0,n-1]} "
        f"and follow the stored subinterval splits to obtain {order(0,n-1)}.",
        f"The minimum is {dp[0,n-1]} scalar multiplications. There are O(n²) intervals "
        "and O(n) choices per interval, giving O(n³) time and O(n²) table space."]


def _interval_schedule(r):
    n = r.randint(6, 9)
    jobs = sorted([(s, s + r.randint(2, 8), r.randint(3, 29))
                   for s in r.sample(range(21), n)], key=lambda x: x[1])
    ends = [b for a, b, w in jobs]
    pred = [bisect_right(ends, a, 0, i) for i, (a, b, w) in enumerate(jobs)]
    best = [0]
    take = []
    for i, (_, _, w) in enumerate(jobs):
        take.append(best[pred[i]] + w)
        best.append(max(best[-1], take[-1]))
    chosen = []
    i = n
    while i:
        i -= 1
        if take[i] > best[i]:
            chosen.append(i)
            i = pred[i]
    chosen.reverse()
    if len(chosen) in (1, n):
        return None

    # Search by time rather than predecessor index.
    @lru_cache(None)
    def free(t):
        return max([0] + [w + free(b) for a, b, w in jobs if a >= t])

    _check(free(0) == best[-1] == sum(jobs[i][2] for i in chosen)
           and all(jobs[i][1] <= jobs[j][0] for i, j in zip(chosen, chosen[1:])),
           "interval_schedule")
    task = (f"Jobs in finish order are {jobs}. Each triple is (start, finish, profit). "
            "Jobs may touch at an endpoint. Which zero-based indices maximize the total "
            "profit on a single machine? Give one optimum.")
    return task, [
        f"Binary search the earlier finish times for each start. The counts p of earlier jobs "
        f"ending no later than that start are {pred}.",
        "Set D[0] = 0 for an empty prefix. Skipping job i leaves D[i]. "
        "Taking it allows precisely the first p[i] earlier jobs as candidates.",
        f"The take values profit[i] + D[p[i]] are {take}. Taking the maximum with "
        f"the skip value at each iteration gives the prefix table {best}.",
        f"Walk backward. On a strict gain, keep i and jump to prefix p[i]. "
        f"Otherwise skip i. In forward order the selected jobs are {chosen}, "
        f"with total profit {best[-1]}.",
        "Sorting and binary searches take O(n log n) time. The table and reconstruction use O(n) space."]


def _mst(r):
    n = r.randint(5, 7)
    vertices = list(range(n))
    pairs = [(i, i+1) for i in range(n-1)]
    pairs += r.sample([(i, j) for i, j in combinations(vertices, 2) if j > i+1], 4)
    edges = [(u, v, w) for (u, v), w in zip(pairs, r.sample(range(1, 50), len(pairs)))]
    r.shuffle(edges)
    parent = list(range(n))
    size = [1]*n

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keep, skip = [], []
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        x, y = root(u), root(v)
        if x == y:
            skip.append(w)
            continue
        if size[x] < size[y]:
            x, y = y, x
        parent[y] = x
        size[x] += size[y]
        keep.append(w)
    # Prim's cut-growing order, based on the unsorted original edges.
    inside = {0}
    prim = []
    while len(inside) < n:
        w, u, v = min((w, u, v) for u, v, w in edges if (u in inside) != (v in inside))
        prim.append(w)
        inside.update((u, v))
    _check(sorted(prim) == keep and len(keep) == n-1, "mst")
    task = (f"An undirected graph on vertices 0 through {n-1} has edges (u,v,cost) "
            f"{edges}. Find a minimum spanning tree and its cost. Identify edges by their unique costs.")
    return task, [
        f"Start with one component per vertex. Process the costs in order {sorted(keep+skip)}.",
        "For each edge (u,v), compare find(u) and find(v). If they differ, merge the components "
        "and keep the edge. It is a cheapest edge crossing the cut of one of these components.",
        f"Scanning the entire list rejects costs {skip} because their endpoints are already "
        f"connected. The retained costs are {keep}.",
        f"The {n-1} retained edges join all vertices without cycles and cost {sum(keep)}. "
        f"Growing a tree from vertex 0 instead chooses costs {prim}, confirming the same tree.",
        "For this connected graph, sorting dominates the O(E log E) time bound with path compression and union by size."]


def _flow(r):
    n = 6
    links = [(0,1),(0,2),(1,3),(1,4),(2,3),(2,4),(3,5),(4,5),(1,2),(3,4)]
    edges = [(u,v,r.randint(1,24)) for u,v in links]
    cap = [[0]*n for _ in range(n)]
    for u,v,w in edges:
        cap[u][v] = w
    res = [row.copy() for row in cap]
    total, trace = 0, []
    while True:
        prev = {0: None}
        q = deque([0])
        while q:
            u = q.popleft()
            for v,w in enumerate(res[u]):
                if w and v not in prev:
                    prev[v] = u
                    q.append(v)
        if 5 not in prev:
            break
        path = [5]
        while path[-1]:
            path.append(prev[path[-1]])
        path.reverse()
        pairs = list(zip(path,path[1:]))
        delta = min(res[u][v] for u,v in pairs)
        for u,v in pairs:
            res[u][v] -= delta
            res[v][u] += delta
        total += delta
        trace.append(f"{' → '.join(map(str,path))} carries {delta}")
    def cut(s):
        return sum(w for u,v,w in edges if u in s and v not in s)
    brute = min(cut({0, *subset}) for k in range(5) for subset in combinations(range(1,5),k))
    net = [sum(cap[u][v]-res[u][v] for v in range(n)) for u in range(n)]
    _check(total == cut(prev) == brute and net == [total,0,0,0,0,-total]
           and all(0 <= res[u][v] <= w for u,v,w in edges), "flow")
    crossing = [w for u,v,w in edges if u in prev and v not in prev]
    task = (f"Directed edges (tail, head, capacity) are {edges}. Find the maximum flow "
            "from 0 to 5 and exhibit a matching cut.")
    return task, [
        "Initialize zero flow. Search by breadth first traversal of positive residual capacities, "
        "visiting neighbors in increasing vertex order.",
        "For each path subtract the smallest residual capacity on its edges and add that amount "
        "on the reverse edges. A reverse step cancels earlier flow.",
        "The successive residual augmentations are " + ", ".join(trace) + f". Together they send {total} units.",
        f"The remaining reachable vertices are {sorted(prev)}. Original edges leaving this set "
        f"have capacities {crossing}, totaling {cut(prev)}.",
        f"No flow can exceed this cut capacity, so {total} is optimal."]


def _dijkstra(r):
    n = r.randint(5, 7)
    pairs = [(i,i+1) for i in range(n-1)]
    pairs += r.sample([(i,j) for i in range(n) for j in range(n) if j not in (i,i+1)], n)
    edges = [(i,j,r.randint(1,30)) for i,j in pairs]
    adj = [[] for i in range(n)]
    for i,j,w in edges:
        adj[i].append((j,w))
    inf = float("inf")
    dist = [0]+[inf]*(n-1)
    pred = {}
    heap = [(0,0)]
    trace = []
    while heap:
        cost,i = heappop(heap)
        if cost != dist[i]:
            continue
        changes = []
        for j,w in adj[i]:
            if cost+w < dist[j]:
                dist[j] = cost+w
                pred[j] = i
                heappush(heap,(cost+w,j))
                changes.append(f"d[{j}] = {cost+w}")
        trace.append(f"Settle {i} at cost {cost}. " +
                     ("Update " + ", ".join(changes) + "." if changes else "No label improves."))
    path = [n-1]
    while path[-1]:
        path.append(pred[path[-1]])
    path.reverse()
    weights = {(u,v):w for u,v,w in edges}
    # Bellman-Ford relaxation, one pass per allowed path length.
    alt = [0]+[inf]*(n-1)
    for _ in range(n-1):
        step = alt.copy()
        for u,v,w in edges:
            step[v] = min(step[v],alt[u]+w)
        alt = step
    _check(alt == dist and sum(weights[u,v] for u,v in zip(path,path[1:])) == dist[-1], "dijkstra")
    task = (f"Run Dijkstra's algorithm from vertex 0 on directed edges (u,v,length) {edges}. "
            f"Give the distances in vertex order and a shortest path to {n-1}. Break queue ties by smaller vertex.")
    return task, [
        "Start with d[0] = 0 and infinity elsewhere. Positive edge lengths guarantee that a minimum "
        "unsettled label cannot be improved through a later vertex. Ignore stale heap entries.",
        *trace,
        f"The distance array is {dist}. Follow the last improving predecessor backward from "
        f"{n-1} and reverse the result to obtain {path}, of length {dist[-1]}."]


def _inversions(r):
    a = [r.randint(-12,22) for _ in range(r.randint(8,14))]
    keys = sorted(set(a))
    tree = [0]*(len(keys)+1)
    rank = [bisect_left(keys,x)+1 for x in a]
    counts = []
    for i,k in enumerate(rank):
        j,s = k,0
        while j:
            s += tree[j]
            j -= j & -j
        counts.append(i-s)
        while k < len(tree):
            tree[k] += 1
            k += k & -k
    _check(counts == [sum(y>x for y in a[:i]) for i,x in enumerate(a)], "inversions")
    task = f"Use a Fenwick tree to count strict inversions in {a}. Equal values must not be counted."
    return task, [
        f"Sort the distinct keys {keys} and assign ranks starting at 1. The input ranks are {rank}.",
        "Process left to right. Before inserting rank k, its inclusive prefix count gives the number "
        "of earlier values no greater than the current one. Subtract it from the number already seen.",
        "To query, accumulate tree[j] while j > 0, replacing j by j − (j & −j). "
        "To insert, restart at k and increment tree[j] while advancing by j & −j up to the last rank.",
        f"The counts of larger predecessors are {counts}. Each inversion has one right endpoint, "
        f"so their sum {sum(counts)} is the answer.",
        "Compression and the tree operations take O(n log n) time with O(n) extra space."]


def _lis(r):
    a = [r.randint(-10,20) for _ in range(r.randint(8,13))]
    tails, endings, links, slots = [],[],[],[]
    for i,x in enumerate(a):
        k = bisect_left(tails,x)
        slots.append(k)
        links.append(endings[k-1] if k else -1)
        if k == len(tails):
            tails.append(x)
            endings.append(i)
        else:
            tails[k], endings[k] = x,i
    j = endings[-1]
    chain = []
    while j != -1:
        chain.append(j)
        j = links[j]
    chain.reverse()
    witness = [a[i] for i in chain]
    dp = []
    for i,x in enumerate(a):
        dp.append(1+max([0]+[dp[j] for j in range(i) if a[j]<x]))
    _check(len(witness) == len(tails) == max(dp) and chain == sorted(set(chain))
           and witness == sorted(set(witness)), "lis")
    if len(witness)<3:
        return None
    task = f"Find a longest strictly increasing subsequence of {a} in O(n log n) time. Give its length and indices starting at 0."
    return task, [
        "Maintain the smallest possible tail for each attainable positive length. "
        "Binary search for the first tail at least x so that equal values never extend the sequence.",
        f"Replace that tail or append if none qualifies. The zero-based update positions are {slots}. "
        f"The final tails are {tails}.",
        "Tail values can come from different subsequences. At each insertion into slot k, "
        "record the current ending index of slot k−1 as predecessor if k is positive.",
        f"Following predecessors from index {endings[-1]} and reversing gives indices {chain} "
        f"and values {witness}. The number of slots proves the optimal length is {len(tails)}."]


def _suffix_array(r):
    n = r.randint(8,13)
    text = ''.join(r.choice("abcd") for _ in range(n))
    letters = sorted(set(text))
    ranks = [letters.index(ch) for ch in text]
    initial = ranks.copy()
    trace = []
    k = 1
    while k<n:
        keys = [(ranks[i],ranks[i+k] if i+k<n else -1) for i in range(n)]
        order = sorted(range(n),key=keys.__getitem__)
        ids = {key:j for j,key in enumerate(sorted(set(keys)))}
        ranks = [ids[x] for x in keys]
        prefixes = [text[i:i+2*k] for i in range(n)]
        _check(ranks == [sorted(set(prefixes)).index(x) for x in prefixes], "suffix ranks")
        trace.append(f"With offset {k}, the new ranks in original position order are {ranks}.")
        if len(ids)==n:
            break
        k *= 2
    _check(order == sorted(range(n),key=lambda i:text[i:]), "suffix array")
    task = f"Construct the suffix array of the string '{text}' by prefix doubling. Use zero-based indices and omit the empty suffix."
    return task, [
        f"Order the characters alphabetically and assign equal characters equal ranks, starting at 0. This gives {initial}.",
        "At length k, sort positions by (rank[i], rank[i+k]). Use −1 for a missing second half "
        "so a shorter matching prefix comes first. Compress equal pairs to equal new ranks.",
        *trace,
        f"All ranks are distinct, so no longer prefix can change the order. The suffix array is {order}.",
        "Comparison sorting each round costs O(n log n), and doubling needs O(log n) rounds, "
        "for O(n log² n) total time."]


def _matching(r):
    n = r.randint(4,6)
    m = r.randint(4,6)
    choices = [sorted(r.sample(range(m),r.randint(1,min(4,m)))) for _ in range(n)]
    owner = {}
    def visit(u,used):
        for v in choices[u]:
            if v in used:
                continue
            used.add(v)
            if v not in owner or visit(owner[v],used):
                owner[v] = u
                return True
        return False
    changes = []
    prefix_sizes = []
    for u in range(n):
        before = owner.copy()
        ok = visit(u,set())
        changed = [(owner[v],v) for v in sorted(owner) if before.get(v)!=owner[v]]
        _check(len(owner) == len(before) + int(ok) == len(set(owner.values()))
               and all(j in choices[i] and i <= u for j, i in owner.items()), "matching prefix")
        prefix_sizes.append(len(owner))
        changes.append(f"For left vertex {u}, " +
                       (f"install pairs {changed}, replacing any previous owners of those right vertices."
                        if ok else "no augmenting path exists for this prefix and the matching stays unchanged."))
    @lru_cache(None)
    def solve(i,mask):
        if i==0:
            return 0
        return max([solve(i-1,mask)]+[1+solve(i-1,mask|(1<<v)) for v in choices[i-1] if not mask&(1<<v)])
    pairs = sorted((u,v) for v,u in owner.items())
    _check(prefix_sizes == [solve(i,0) for i in range(1,n+1)], "matching")
    task = (f"In a bipartite graph the {n} left vertices have right-neighbor lists {choices} "
            f"in order. There are {m} right vertices. Both sides start at index 0. Find a maximum matching.")
    return task, [
        "Start empty and add left vertices in order. Search the neighbor lists from smallest to "
        "largest. Mark each visited right vertex for this search only. If occupied, try to reroute its owner.",
        *changes,
        "Adding a single left vertex can increase the optimum by at most one. If it does increase, "
        "an augmenting path must start there since the previous matching was maximum on the old prefix.",
        f"The final (left, right) pairs are {pairs}. No endpoint is repeated, and the optimum size is {len(pairs)}."]


def _karatsuba(r):
    base = 10**r.randint(2,4)
    a,b = [r.randint(base,base*base-1) for _ in range(2)]
    hi,lo = divmod(a,base)
    hj,lj = divmod(b,base)
    top,low = hi*hj,lo*lj
    mix = (hi+lo)*(hj+lj)
    cross = mix-top-low
    value = top*base**2+cross*base+low
    _check(value == a*b and cross == hi*lj+hj*lo, "karatsuba")
    task = f"Compute {a} × {b} by one Karatsuba split in base {base}. Explain how three products replace four."
    return task, [
        f"Write the operands as {hi} × {base} + {lo} and {hj} × {base} + {lj}.",
        f"The high product is {hi} × {hj} = {top} and the low product is {lo} × {lj} = {low}.",
        f"Multiply the two sums of parts to get {hi+lo} × {hj+lj} = {mix}. "
        f"Subtract both known products to isolate the two mixed terms, giving {cross}.",
        f"Restore place values. The result is {top} × {base}² + {cross} × {base} + {low} = {value}.",
        "With balanced recursive splits of n digits, three products of roughly half the size "
        "and linear work per split give O(n^log₂(3)) time."]


_SOLVERS = {f.__name__[1:]: f for f in (
    _matrix_chain, _interval_schedule, _mst, _flow, _dijkstra, _inversions,
    _lis, _suffix_array, _matching, _karatsuba)}
METHODS = tuple(_SOLVERS)


def generate(rng, method=None):
    """Return a distinct-input candidate. The caller deduplicates and assigns splits."""
    method = rng.choice(METHODS) if method is None else method
    item = _SOLVERS[method](rng)
    if item is None:
        return None
    task, steps = item
    return task, steps, method
