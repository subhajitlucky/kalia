"""Procedural translation and deduction examples for the Phase 1C CPU builder."""

from fractions import Fraction
from itertools import permutations


def _tickets(r):
    low, high = sorted(r.sample(range(12, 100), 2))
    x, y = r.randint(12, 280), r.randint(12, 280)
    n, total = x+y, high*x+low*y
    assert divmod(total-low*n, high-low) == (x, 0)
    prompt = r.choice((
        f'A theater sold {n} seats at either {low} or {high} dollars each, collecting {total} dollars.',
        f'Ticket sales totaled {total} dollars for {n} tickets. Each ticket cost {high} dollars for premium seating or {low} dollars for standard seating.',
    ))
    return 'ticket_mix', (n, low, high, total), prompt + ' Set up and solve an equation for the number sold at the higher price.', [
        f'Let x count the more expensive tickets. The other {n} - x tickets cost {low} dollars each.',
        f'Adding both revenues gives {high}x + {low}({n} - x) = {total}.',
        f'Subtracting the all-standard cost of {low*n} leaves {high-low}x = {total-low*n}.',
        f'Dividing by the price difference gives x = {x}.'
    ], str(x)


def _blend(r):
    a, m, b = sorted(r.sample(range(10, 96), 3))
    known = (b-m)*r.randint(2, 60)
    x = (m-a)*known//(b-m)
    assert Fraction(a*known+b*x, known+x) == m
    prompt = r.choice((
        f'A mill has {known} kg of flour blend containing {a}% rye by mass. How many kilograms of a {b}% rye blend should it add to obtain {m}% rye?',
        f'The target is a grain mix with {m}% rye by mass. Combine all {known} kg of a {a}% rye mix with some {b}% rye mix. What mass in kg of the richer mix is needed?',
    ))
    return 'rye_fraction', (a, b, m, known), prompt + ' Write and solve the mass balance.', [
        f'Adding x kg makes the total mass {known} + x kg.',
        f'Equate the rye masses and multiply by 100 to obtain {a}({known}) + {b}x = {m}({known} + x).',
        f'Collecting terms gives ({b} - {m})x = ({m} - {a})({known}) = {(m-a)*known}.',
        f'The required mass is {(m-a)*known}/{b-m} = {x} kg.'
    ], str(x)


def _plans(r):
    a, b = sorted(r.sample(range(12, 140), 2))
    base, x = r.randint(30, 500), r.randint(15, 480)
    fee = base + (b-a)*x
    assert fee+a*x == base+b*x and fee+a*(x-1) > base+b*(x-1)
    prompt = r.choice((
        f'Two print shops quote in cents. One charges {fee} up front plus {a} per page. The other charges {b} per page plus a fixed {base}.',
        f'A print order has two pricing options. The first costs {fee} cents plus {a} cents per page. The second costs {base} cents plus {b} cents per page.',
    ))
    return 'cost_intersection', (fee, a, base, b), prompt + ' Write an equation and determine the page count at which both quotes agree.', [
        f'For x pages the total costs in cents are {fee} + {a}x and {base} + {b}x.',
        f'Equating them gives {fee} + {a}x = {base} + {b}x.',
        f'The first quote costs {b-a} cents less per page but {fee-base} cents more up front, so {fee-base} = {b-a}x.',
        f'Divide to obtain {x} pages. Each quote then costs {fee+a*x} cents.'
    ], str(x)


def _route(r):
    slow, fast = sorted(r.sample(range(25, 121), 2))
    x, y = r.randint(10, 288), r.randint(10, 288)
    n = x+y
    dist = Fraction(fast*x+slow*y, 60)
    assert Fraction(60*dist-slow*n, fast-slow) == x
    prompt = r.choice((
        f'A train covers {dist} km in {n} minutes. It travels at {fast} km/h for part of the trip and at {slow} km/h for the rest.',
        f'During a {n}-minute journey a vehicle moves at only two speeds, {slow} and {fast} km/h. The odometer records {dist} km of travel.',
    ))
    return 'two_speeds', (slow, fast, n, int(60*dist)), prompt + ' Form a distance equation and solve for the minutes spent at the faster speed.', [
        f'Let x be the faster travel time in minutes. The slower part lasts {n} - x minutes.',
        f'Convert minutes to hours to write {fast}x/60 + {slow}({n} - x)/60 = {dist}.',
        f'Multiplying by 60 gives {fast-slow}x + {slow*n} = {60*dist}.',
        f'Subtract {slow*n} and divide by {fast-slow} to get x = {x} minutes.'
    ], str(x)


def _rows(r):
    x, extra, unused = r.randint(15, 150), r.randint(10, 75), r.randint(2, 90)
    n = x*(x+extra)-unused
    assert (x-1)*(x-1+extra) < n+unused < (x+1)*(x+1+extra)
    assert (extra**2+4*(n+unused)) == (2*x+extra)**2
    prompt = r.choice((
        f'A hall has equal rows of seats. Each row has {extra} more seats than the number of rows. With {n} people seated individually, {unused} seats are empty.',
        f'A rectangular tray holds {n} filled slots and {unused} empty slots. Its column count exceeds its row count by {extra}.',
    ))
    return 'row_equation', (extra, unused, n), prompt + ' Write a quadratic equation and find the number of rows.', [
        f'For x rows there are x + {extra} positions per row. Hence x(x + {extra}) = {n} + {unused} = {n+unused}.',
        f'Write x² + {extra}x - {n+unused} = 0. The discriminant is {extra}² + 4({n+unused}) = {(2*x+extra)**2}.',
        f'Its square root is {2*x+extra}. The quadratic formula gives (-{extra} ± {2*x+extra})/2.',
        f'The negative root {-extra-x} cannot count rows. The positive root is {x}.'
    ], str(x)


def _tags(r):
    ids = r.sample(range(10, 100), 6)
    colors = [r.randrange(2) for _ in ids]
    pairs = [(i, i+1, colors[i] == colors[i+1]) for i in range(5)]
    r.shuffle(pairs)
    clues = [f'{ids[i]} and {ids[j]} have ' + ('the same color' if same else 'different colors')
             for i, j, same in pairs]
    labels = ('red', 'blue')
    prompt = r.choice(('Each tag is either red or blue.', 'A sorter marks every tag with exactly one color, red or blue.'))
    prompt += f' Tag {ids[0]} is {labels[colors[0]]}. ' + '. '.join(clues) + f'. What color is tag {ids[-1]}?'
    # Check all two-color assignments, including uniqueness.
    masks = [m for m in range(64) if m & 1 == colors[0] and
             all((((m >> i) ^ (m >> j)) & 1) != same for i, j, same in pairs)]
    assert masks == [sum(c << i for i, c in enumerate(colors))]
    steps = []
    for i in range(1, 6):
        reason = 'matches' if colors[i] == colors[i-1] else 'differs from'
        steps.append(f'Tag {ids[i]} {reason} tag {ids[i-1]}, which is {labels[colors[i-1]]}. Thus {ids[i]} is {labels[colors[i]]}.')
    return 'tag_colors', tuple(ids+colors), prompt, steps, labels[colors[-1]]


def _rooms(r):
    teams = r.sample(range(10, 100), 4)
    rooms = r.sample(range(100, 300), 4)
    choices = {team: sorted([rooms[i]] + r.sample(rooms[:i], r.randint(1,i) if i else 0))
               for i, team in enumerate(teams)}
    target = r.randint(1,3)
    order = r.sample(teams, 4)
    prompt = r.choice(('Four teams must use different rooms.', 'Assign one room per team with no room shared.'))
    prompt += ' Permitted rooms by team are ' + ', '.join(f'{t} → {choices[t]}' for t in order)
    prompt += f'. Which room must team {teams[target]} use?'
    assert [p for p in permutations(rooms) if all(a in choices[t] for t, a in zip(teams, p))] == [tuple(rooms)]
    steps = [f'Team {teams[0]} has only room {rooms[0]} available.']
    for i in range(1, 4):
        used = sorted(set(rooms[:i]).intersection(choices[teams[i]]))
        assert set(choices[teams[i]])-set(used)=={rooms[i]}
        steps.append(f'Team {teams[i]} can use {choices[teams[i]]}. Exclude the occupied choices {used} to leave room {rooms[i]}.')
    return 'room_exclusion', tuple(teams+rooms), prompt, steps, str(rooms[target])


def _reports(r):
    ids = sorted(r.sample(range(10, 100), 6))
    groups = [sorted(r.sample(ids, 3)) for _ in range(4)]
    if len({tuple(g) for g in groups}) != 4:
        return None
    counts = [sum(i in g for g in groups) for i in ids]
    possible = [n for n in (1, 2, 3) if counts.count(n) == 1]
    if not possible:
        return None
    n = r.choice(possible)
    x = ids[counts.index(n)]
    assert [i for i in ids if sum(i not in g for g in groups) == 4-n] == [x]
    prompt = r.choice((f'Exactly one locker in {ids} holds a parcel.', f'A parcel is in one of the lockers numbered {ids}.'))
    prompt += ' Each of four reports claims that its list contains the correct locker. The lists are ' + ', '.join(map(str, groups))
    prompt += f'. Exactly {n} of the four reports ' + ('is' if n == 1 else 'are') + ' true. Which locker holds the parcel?'
    return 'report_consistency', tuple(ids+[n]+[i for g in groups for i in g]), prompt, [
        'If a locker holds the parcel, precisely the reports listing that locker are true.',
        f'In locker order {ids}, the numbers of appearances are {counts}.',
        f'Only locker {x} appears in exactly {n} of the lists. All other lists exclude it.'
    ], str(x)


def _prereqs(r):
    a, b, c, d, e, f = r.sample(range(10, 100), 6)
    links = [(a,b), (a,c), (b,d), (c,d), (d,e), (f,c)]
    r.shuffle(links)
    target = r.choice([a, c, f])
    prompt = r.choice(('Each job must wait for all its prerequisites.', 'No job can begin until every prerequisite has finished.'))
    prompt += f' In each pair (job, prerequisite), the second job must finish first. The complete list of direct requirements is {links}.'
    prompt += f' Which jobs must finish before job {target} starts? List them in increasing numerical order.'
    todo = {target}
    seen = set()
    steps = []
    while todo:
        nxt = {j for i, j in links if i in todo} - seen
        if not nxt:
            break
        steps.append(f'Checking the direct requirements of {sorted(todo)} adds {sorted(nxt)}.')
        seen.update(nxt)
        todo = nxt
    # In a DAG, a job must precede the target iff no legal order puts it later.
    # Verify via transitive closure in a different traversal order.
    closure = set(links)
    for v in sorted((a,b,c,d,e,f)):
        closure |= {(i,j) for i,k in closure for h,j in closure if k == h == v}
    assert seen == {j for i,j in closure if i == target}
    steps.append(f'No further jobs are required. Counting each job once gives {sorted(seen)}.')
    return 'prerequisite_closure', (a,b,c,d,e,f,target), prompt, steps, ', '.join(map(str, sorted(seen)))


def _line(r):
    ids = r.sample(range(10, 100), 5)
    edges = list(zip(ids, ids[1:]))
    r.shuffle(edges)
    rank = r.randint(2, 4)
    prompt = r.choice(('Five numbered carts stand in a line.', 'Five carts occupy distinct positions along a straight track.'))
    clues = [r.choice((f'{a} is left of {b}', f'{b} is right of {a}')) for a,b in edges]
    prompt += ' ' + '. '.join(clues) + f'. Which cart occupies position {rank} counting from the left starting at 1?'
    assert [p for p in permutations(ids) if all(p.index(a)<p.index(b) for a,b in edges)] == [tuple(ids)]
    return 'cart_order', tuple(ids+[rank]), prompt, [
        f'Rewrite the clues as (left, right) pairs to get {edges}.',
        f'Cart {ids[0]} never appears on the right. Following the pairs from it gives {ids[0]} then {ids[1]} then {ids[2]}.',
        f'Continuing from {ids[2]} adds {ids[3]} and {ids[4]}. The resulting order {ids} accounts for every cart.',
        f'Counting from the left, position {rank} belongs to cart {ids[rank-1]}.'
    ], str(ids[rank-1])


_METHODS = {
    'F': (_tickets, _blend, _plans, _route, _rows),
    'G': (_tags, _rooms, _reports, _prereqs, _line),
}


def generate(k, r):
    return r.choice(_METHODS[k])(r)
