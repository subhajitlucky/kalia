"""Phase 1C exact worked examples. The caller owns randomness and deduplication."""

from fractions import Fraction as Q
from math import gcd, lcm, isqrt


def _trimmed_decimal(n, places):
    """Render a nonnegative scaled integer without rounding."""
    whole, part = divmod(n, 10**places)
    return f"{whole}.{part:0{places}d}".rstrip("0").rstrip(".")


def _offset(n):
    return f"+ {n}" if n >= 0 else f"- {-n}"


def _reduce(n, d):
    factor = gcd(n, d)
    if factor == 1:
        return "The numerator and denominator are coprime, so the fraction is in lowest terms."
    return f"Divide numerator and denominator by their greatest common divisor, {factor}, to get {Q(n, d)}."


def _fractions(r):
    mode = r.randrange(6)
    pick = r.randint
    if mode < 2:
        b, d = sorted(r.sample(range(11, 100), 2))
        a, c = pick(2, b - 1), pick(2, d - 1)
        while gcd(a, b) != 1:
            a = pick(2, b - 1)
        while gcd(c, d) != 1:
            c = pick(2, d - 1)
        args = (a, b, c, d)
        if mode == 0:
            common = lcm(b, d)
            left, right = a * (common // b), c * (common // d)
            n = left + right
            value = Q(n, common)
            assert (value - Q(c, d)) * b == a
            return "fraction_sum", args, r.choice((
                f"Add {a}/{b} and {c}/{d}. Give the result in lowest terms.",
                f"What is {a}/{b} + {c}/{d} as a single reduced fraction?",
            )), [
                f"The least common multiple of {b} and {d} is {common}.",
                f"Rewrite the addends as {left}/{common} and {right}/{common}.",
                f"Add the numerators to obtain {n}/{common}.",
                _reduce(n, common),
            ], str(value)
        n, den = a * d, b * c
        value = Q(n, den)
        assert value * Q(c, d) == Q(a, b)
        return "fraction_quotient", args, r.choice((
            f"Divide {a}/{b} by {c}/{d} and simplify.",
            f"Express ({a}/{b}) ÷ ({c}/{d}) in lowest terms.",
        )), [
            f"The reciprocal of the nonzero divisor is {d}/{c}.",
            f"Multiplying gives ({a} × {d})/({b} × {c}) = {n}/{den}.",
            _reduce(n, den),
        ], str(value)
    if mode == 2:
        a, b = sorted(r.sample(range(101, 10000), 2), reverse=True)
        a = a*10 + pick(1, 9)
        if b % 10 == 0:
            return None
        x, y = _trimmed_decimal(a, 3), _trimmed_decimal(b, 2)
        result = _trimmed_decimal(a - 10*b, 3)
        assert Q(result) + Q(y) == Q(x)
        return "decimal_difference", (a, b), r.choice((
            f"Subtract {y} from {x}. Write the exact decimal result.",
            f"A ribbon measures {x} m. After cutting off {y} m, how many metres remain?",
        )), [
            f"Use thousandths for both quantities. {x} is {a} thousandths and {y} is {10*b} thousandths.",
            f"Subtract to get {a} - {10*b} = {a-10*b} thousandths.",
            f"Divide by 1000 to obtain {result}.",
        ], result
    if mode == 3:
        a, b = pick(1001, 9999), pick(101, 999)
        if a % 10 == 0 or b % 10 == 0:
            return None
        x, y = _trimmed_decimal(a, 2), _trimmed_decimal(b, 1)
        result = _trimmed_decimal(a*b, 3)
        assert Q(result) / Q(y) == Q(x)
        return "decimal_product", (a, b), r.choice((
            f"Multiply {x} by {y} without rounding.",
            f"A sheet is {x} cm long and {y} cm wide. What is its rectangular area in square centimetres?",
        )), [
            f"Write the factors as {a}/100 and {b}/10.",
            f"The numerators multiply to {a*b} and the denominators to 1000.",
            f"Moving the decimal point three places left gives {result}.",
        ], result
    if mode == 4:
        base, p, q = pick(100, 9999), pick(10, 80), pick(10, 80)
        first = _trimmed_decimal(base*(100+p), 2)
        result = _trimmed_decimal(base*(100+p)*(100-q), 4)
        assert Q(first) == base + Q(base*p, 100)
        assert Q(result) + Q(first)*Q(q, 100) == Q(first)
        return "successive_percent", (base, p, q), r.choice((
            f"Increase {base} by {p}%, then decrease the new value by {q}%. What is the exact final value?",
            f"An index starts at {base}. It rises {p}% one month and falls {q}% the next. Where does it end?",
        )), [
            f"After the rise the value is {base} × {100+p}/100 = {first}.",
            f"The decrease applies to {first}, leaving {100-q}% of that value.",
            f"Multiply {first} by {100-q}/100 to get {result}.",
        ], result
    amount, p = pick(1001, 99999), pick(10, 89)
    reduced = _trimmed_decimal(amount*(100-p), 4)
    original = _trimmed_decimal(amount, 2)
    assert Q(reduced) * 100 / (100-p) == Q(original)
    assert Q(original) - Q(reduced) == Q(original)*p/100
    return "reverse_discount", (amount*(100-p), p), r.choice((
        f"After a {p}% reduction, a quantity equals {reduced}. What was its original value?",
        f"A reading fell by {p}% to {reduced}. Find the reading before the drop.",
    )), [
        f"The new reading represents {100-p}% of the original.",
        f"One percent of the original is {reduced} divided by {100-p}, or {_trimmed_decimal(amount, 4)}.",
        f"Multiply by 100 to recover {original}.",
    ], original


def _algebra(r):
    mode = r.randrange(6)
    pick = r.randint
    a, b = pick(11, 79), pick(11, 99)
    c, d = pick(2, 10), pick(11, 499)
    if mode == 0:
        if d == b:
            return None
        x = Q(d-b, a-c)
        assert a*x+b == c*x+d
        eq = f"{a}x + {b} = {c}x + {d}"
        return "linear_both_sides", (a, b, c, d), r.choice((
            f"Solve {eq} for x exactly.",
            f"Which value of x makes the two sides equal in {eq}?",
        )), [
            f"Subtract {c}x from each side to get {a-c}x + {b} = {d}.",
            f"Subtract {b} to leave {a-c}x = {d-b}.",
            f"Divide by {a-c} to obtain x = {x}.",
        ], str(x)
    if mode == 1:
        x = Q(d+a*b, a+c)
        assert a*(x-b) == d-c*x
        eq = f"{a}(x - {b}) = {d} - {c}x"
        return "distribute_linear", (a, b, c, d), r.choice((
            f"Expand the brackets and solve {eq}.",
            f"Find the exact root of the equation {eq}.",
        )), [
            f"Distribute {a} to get {a}x - {a*b} = {d} - {c}x.",
            f"Add {c}x and {a*b} to both sides. This gives {a+c}x = {d+a*b}.",
            f"Divide through by {a+c} to get x = {x}.",
        ], str(x)
    if mode == 2:
        x = Q(a*d+c*b, a-c)
        assert (x+b)/a == (x-d)/c
        eq = f"(x + {b})/{a} = (x - {d})/{c}"
        return "clear_denominators", (b, a, d, c), r.choice((
            f"Solve the proportion {eq} for x.",
            f"For what x do the fractions in {eq} agree?",
        )), [
            f"Multiply both sides by {a*c} to get {c}(x + {b}) = {a}(x - {d}).",
            f"Expanding gives {c}x + {c*b} = {a}x - {a*d}.",
            f"Move the variable terms to the right and constants to the left. Then {a*d+c*b} = {a-c}x.",
            f"Division by {a-c} yields x = {x}.",
        ], str(x)
    if mode == 3:
        total = pick(11, 199)
        x = Q(d+c*total, a+c)
        y = total-x
        assert x+y == total and a*x-c*y == d
        eq = f"x + y = {total} and {a}x - {c}y = {d}"
        return "system_elimination", (total, a, c, d), r.choice((
            f"Find the ordered pair (x, y) satisfying {eq}.",
            f"Solve the simultaneous equations {eq}. Give (x, y) in that order.",
        )), [
            f"Multiply the first equation by {c} to get {c}x + {c}y = {c*total}.",
            f"Add the second equation to cancel y. The result is {a+c}x = {d+c*total}.",
            f"Divide to get x = {x}. Substitute into the first equation to get y = {total} - {x} = {y}.",
        ], f"({x}, {y})"
    if mode == 4:
        u, v = sorted(r.sample(range(-499, 500), 2))
        if not u or not v or abs(u+v) < 10:
            return None
        linear, const = -u-v, u*v
        disc = linear**2 - 4*const
        root = isqrt(disc)
        assert root**2 == disc and (-linear-root, -linear+root) == (2*u, 2*v)
        eq = f"x² {_offset(linear)}x {_offset(const)} = 0"
        return "quadratic_factors", (linear, const), r.choice((
            f"Factor and solve {eq}. List the roots in increasing order.",
            f"Find both roots of {eq}, smaller first.",
        )), [
            f"Look for two integers with sum {linear} and product {const}.",
            f"The pair {-u} and {-v} works, giving (x {_offset(-u)})(x {_offset(-v)}) = 0.",
            f"One factor must vanish, so x = {u} or x = {v}.",
        ], f"{u}, {v}"
    lo, hi = Q(b-d, a), Q(b+d, a)
    assert lo < hi and abs(a*lo-b) == abs(a*hi-b) == d
    eq = f"|{a}x - {b}| = {d}"
    return "absolute_linear", (a, b, d), r.choice((
        f"Solve {eq}. Give all solutions in increasing order.",
        f"Which real numbers satisfy {eq}? List them from least to greatest.",
    )), [
        f"The expression inside the absolute value can equal either {-d} or {d}.",
        f"Adding {b} in the first case gives {a}x = {b-d}, so x = {lo}.",
        f"In the second case {a}x = {b+d}, so x = {hi}.",
    ], f"{lo}, {hi}"


def generate(k, r):
    """Return method, canonical integer inputs, question, steps and answer, or None."""
    return {"D": _fractions, "E": _algebra}[k](r)
