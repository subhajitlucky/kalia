"""Exact worked examples for numerical reasoning and civilian robotics."""

from fractions import Fraction


def _require(ok):
    if not ok:
        raise ArithmeticError("Phase 1C independent solution disagrees")


def _numbers(values):
    return ", ".join(map(str, values))


def _decimal(n, places):
    whole, part = divmod(n, 10**places)
    return f"{whole}.{part:0{places}d}"


def _numbers_task(r):
    take, choose = r.randint, r.choice
    mode = r.randrange(6)
    if mode == 0:
        whole = take(10, 999)
        p = take(1, 3)
        scale = 10**(4-p)
        a = whole*10**p + take(1, 10**p-1)
        b = a*scale + choose((-1, 1))*take(1, scale-1)
        x, y = _decimal(a, p), _decimal(b, 4)
        greater = r.randrange(2)
        which = "larger" if greater else "smaller"
        q = choose((f"Which decimal is {which}, {x} or {y}?",
                    f"Select the {which} value from {y} and {x}."))
        relation = ">" if a*scale > b else "<"
        ans = x if (a*scale > b) == bool(greater) else y
        _require(Fraction(ans) == (max if greater else min)(Fraction(x), Fraction(y)))
        return "decimal_compare", (a, p, b, greater), q, [
            f"Append zeros after the decimal digits so that {x} becomes {_decimal(a*scale, 4)}.",
            f"In ten-thousandths the comparison is {a*scale} {relation} {b}. The {which} value is {ans}."
        ], ans
    if mode == 1:
        n = take(1000000, 9999999)
        i, j = sorted(r.sample(range(6), 2))
        names = ("ones", "tens", "hundreds", "thousands", "ten-thousands", "hundred-thousands")
        lo, hi = 10**i, 10**j
        a, b = n//lo % 10, n//hi % 10
        if a == b:
            return None
        q = choose((f"Swap the {names[i]} and {names[j]} digits of {n}. What number results?",
                    f"In {n}, exchange the digits in the {names[j]} and {names[i]} places. Write the new integer."))
        ans = n + (a-b)*(hi-lo)
        digits = list(str(n))
        digits[-1-i], digits[-1-j] = digits[-1-j], digits[-1-i]
        _require(ans == int("".join(digits)))
        return "digit_exchange", (n, i, j), q, [
            f"The digit at place value {lo} is {a}, and the digit at place value {hi} is {b}.",
            f"Removing their contributions leaves {n-a*lo-b*hi}.",
            f"Put them back in reverse positions to get {n-a*lo-b*hi} + {b} × {lo} + {a} × {hi} = {ans}."
        ], str(ans)
    if mode == 2:
        unit = 10**take(1, 5)
        n = take(100000, 9999999)
        if n % unit == 0:
            return None
        q = choose((f"Round {n} to the nearest multiple of {unit}. Round ties upward.",
                    f"Which multiple of {unit} is closest to {n}? Choose the higher one in a tie."))
        low = n//unit*unit
        high = low + unit
        ans = low if n-low < high-n else high
        _require(ans == ((2*n+unit)//(2*unit))*unit)
        reason = "The distances tie, so round upward" if n-low == high-n else "Choose the closer multiple"
        return "round_multiple", (n, unit), q, [
            f"The neighboring multiples are {low} and {high}.",
            f"The lower one is {n-low} away and the higher one is {high-n} away.",
            f"{reason}, giving {ans}."
        ], str(ans)
    if mode == 3:
        values = r.sample(range(-9999, 0), 4) + r.sample(range(10, 10000), 3)
        r.shuffle(values)
        rank = take(2, 6)
        ordinal = ("second", "third", "fourth", "fifth", "sixth")[rank-2]
        q = choose((f"Find the {ordinal} smallest integer in {_numbers(values)}.",
                    f"After sorting {_numbers(values)} in increasing order, which number is {ordinal}?"))
        ordered = sorted(values)
        ans = ordered[rank-1]
        _require(sum(v < ans for v in values) == rank-1)
        return "signed_rank", (*values, rank), q, [
            "Negative numbers come first. Among them, a larger absolute value means a smaller number.",
            f"The order is {_numbers(ordered)}. Counting from one, position {rank} contains {ans}."
        ], str(ans)
    if mode == 4:
        target = take(1000, 90000)
        gaps = r.sample(range(10, 990), 4)
        values = [target+g*s for g, s in zip(gaps, (-1, 1, -1, 1))]
        r.shuffle(values)
        q = choose((f"Which number in {_numbers(values)} is nearest to {target}?",
                    f"Choose the value closest to {target} from {_numbers(values)}."))
        distances = [abs(x-target) for x in values]
        ans = values[distances.index(min(distances))]
        _require(all((ans-target)**2 < (v-target)**2 for v in values if v != ans))
        return "nearest_value", (target, *values), q, [
            f"Subtract {target} from each number and take absolute values.",
            f"The distances in the given order are {_numbers(distances)}.",
            f"The smallest distance is {min(distances)}, which belongs to {ans}."
        ], str(ans)
    b, d = r.sample(range(50, 999), 2)
    a, c = take(10, b-1), take(10, d-1)
    if a*d == b*c:
        return None
    q = choose((f"Which of {a}/{b} and {c}/{d} is larger? Give a reduced fraction.",
                f"Compare {c}/{d} with {a}/{b}. Write the greater value in lowest terms."))
    ans = Fraction(a, b) if a*d > b*c else Fraction(c, d)
    _require(ans == max(Fraction(a, b), Fraction(c, d)))
    return "fraction_compare", (a, b, c, d), q, [
        f"Use the common positive denominator {b} × {d} = {b*d}.",
        f"The numerators become {a} × {d} = {a*d} and {c} × {b} = {c*b}.",
        f"Divide both terms of {max(a*d, c*b)}/{b*d} by {b*d//ans.denominator} to obtain {ans} in lowest terms."
    ], str(ans)


def _robot_task(r):
    take, choose = r.randint, r.choice
    mode = r.randrange(6)
    if mode == 0:
        speed, time = take(330, 355), 2*take(500, 15000)
        q = choose((f"A stationary robot times a sound pulse to a fixed wall and back at {time} microseconds.",
                    f"A robot at rest receives an echo from a stationary wall {time} microseconds after transmission."))
        q += f" The pulse retraces its path at a constant sound speed of {speed} m/s. What is the exact one-way path length in millimetres?"
        distance = Fraction(speed*time, 2000)
        _require(2*distance/1000/speed == Fraction(time, 10**6))
        return "echo_range", (speed, time), q, [
            f"In one microsecond sound travels {speed}/1000 mm.",
            f"The entire round trip covers {speed} × {time} / 1000 = {2*distance} mm.",
            f"Each leg is half this distance, or {distance} mm."
        ], str(distance)
    if mode == 1:
        pitch, resolution = take(10, 50), choose((400, 800, 1000, 1600, 2000, 3200, 4000))
        count = take(101, 32000)
        q = choose((f"A lab robot advances {pitch} mm per screw turn. Its encoder records {resolution} counts per turn.",
                    f"On a linear stage, each full screw turn moves the carriage {pitch} mm and produces {resolution} encoder counts."))
        q += f" With uniform motion per count and no slip, how many millimetres does it advance in {count} forward counts? Give the exact value."
        turns = Fraction(count, resolution)
        ans = turns*pitch
        full, extra = divmod(count, resolution)
        _require((ans-full*pitch)*resolution == extra*pitch)
        return "screw_encoder", (pitch, resolution, count), q, [
            f"Divide {count} counts by {resolution} counts per turn to get {turns} turns.",
            f"Multiply by the lead to obtain ({turns}) × {pitch} = {ans} mm."
        ], str(ans)
    if mode == 2:
        mass, height, efficiency = take(12, 200), take(10, 800), take(50, 95)
        q = choose((f"A warehouse lift raises a total moving mass of {mass} kg through {height} cm at constant speed.",
                    f"A robot hoist lifts a total moving mass of {mass} kg by {height} cm without changing speed."))
        q += f" If {efficiency}% of the input energy becomes gravitational potential energy, find the exact input in joules. Use g = 9.8 m/s²."
        gain = Fraction(98*mass*height, 1000)
        ans = gain*100/efficiency
        _require(ans*Fraction(efficiency, 100)/mass/Fraction(49, 5) == Fraction(height, 100))
        return "lift_efficiency", (mass, height, efficiency), q, [
            f"The rise in metres is {height}/100. The gain in potential energy is {mass} × 9.8 × {height}/100 = {gain} J.",
            f"Divide this useful energy by {efficiency}/100 to obtain ({gain}) × 100/{efficiency} = {ans} J."
        ], str(ans)
    if mode == 3:
        a, b = take(12, 120), take(12, 120)
        u, v = sorted(r.sample(range(10, 200), 2), reverse=True)
        q = choose((f"Two lab carts latch together when the {a} kg cart moving at {u} cm/s catches the {b} kg cart moving at {v} cm/s.",
                    f"Two carts of masses {a} kg and {b} kg travel at {u} cm/s and {v} cm/s respectively and then couple."))
        q += " Both initially travel in the same direction on a straight track. Neglect external impulse. What is their exact common speed in cm/s?"
        ans = Fraction(a*u+b*v, a+b)
        _require(v < ans < u and a*(u-ans) == b*(ans-v))
        return "cart_coupling", (a, u, b, v), q, [
            f"The momenta point the same way, so the total is {a} × {u} + {b} × {v} = {a*u+b*v} kg·cm/s.",
            f"Momentum is conserved. Divide by the combined mass of {a+b} kg to get {ans} cm/s."
        ], str(ans)
    if mode == 4:
        baseline, focal, disparity = take(40, 220), take(300, 1800), take(12, 200)
        q = choose((f"A robot's rectified stereo cameras have a baseline of {baseline} mm and a focal length of {focal} pixels.",
                    f"A sorting robot uses a rectified camera pair spaced {baseline} mm apart with focal length {focal} pixels."))
        q += f" With parallel optical axes and equal principal points, a part has horizontal disparity {disparity} pixels. Find its exact depth in mm using the pinhole model."
        ans = Fraction(baseline*focal, disparity)
        _require(Fraction(baseline, 1)/ans == Fraction(disparity, focal))
        return "stereo_depth", (baseline, focal, disparity), q, [
            f"By similar triangles, disparity divided by focal length equals baseline divided by depth Z. Thus {disparity}/{focal} = {baseline}/Z.",
            f"Solving gives Z = {baseline} × {focal} / {disparity} = {ans} mm."
        ], str(ans)
    speed, distance, delay = take(50, 900), take(450, 3000), take(12, 400)
    q = choose((f"A conveyor carries a carton at {speed} mm/s. A sensor detects it {distance} mm before a labeling station.",
                f"When a carton triggers a sensor it is {distance} mm upstream of a labeler. The belt runs at {speed} mm/s."))
    q += f" The actuator responds {delay} ms after a command. At constant belt speed with no slip, exactly how many milliseconds after detection should the command be sent for labeling on arrival?"
    arrival = Fraction(1000*distance, speed)
    ans = arrival-delay
    _require(ans > 0 and distance-speed*ans/1000 == Fraction(speed*delay, 1000))
    return "conveyor_timing", (speed, distance, delay), q, [
        f"Divide travel distance by speed and convert seconds to milliseconds. Arrival takes {distance} × 1000 / {speed} = {arrival} ms.",
        f"Allow for the actuator delay by sending the command at {arrival} − {delay} = {ans} ms."
    ], str(ans)


def generate(k, r):
    return {"B": _numbers_task, "H": _robot_task}[k](r)
