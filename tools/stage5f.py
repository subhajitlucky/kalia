"""Civilian robotics exercises. Import in the Kaggle CPU build only."""
from fractions import Fraction as F

METHODS = (
    "wheel_twist", "arm_jacobian", "virtual_work", "redundant_rates",
    "kalman_position", "correlated_fusion", "finite_horizon_lqr", "sampled_poles",
    "impedance_tuning", "minimum_jerk", "two_axis_inertia", "spring_contact",
)


def _check(ok, method):
    if not ok:
        raise ArithmeticError(method)


def _vec(*items):
    return "(" + ", ".join(map(str, items)) + ")"


def _heading(rng):
    p, q = rng.randint(2, 13), rng.randint(1, 12)
    q *= rng.choice((-1, 1))
    c = F(p*p - q*q, p*p + q*q)
    s = F(2*p*q, p*p + q*q)
    _check(c*c + s*s == 1, "rotation")
    return c, s


def generate(rng):
    method = rng.choice(METHODS)
    ri = rng.randint

    def signed():
        return ri(1, 18) * rng.choice((-1, 1))

    steps = []
    add = steps.append
    if method == "wheel_twist":
        radius, track = F(ri(3, 15), 100), F(ri(31, 98), 100)
        left, right = rng.sample(range(-12, 13), 2)
        c, s = _heading(rng)
        if left + right == 0:
            return None
        task = (f"A differential-drive service robot rolls without slip. Wheel radius is {radius} m, "
                f"track width is {track} m, and the left and right rates are {left} and {right} rad/s, "
                f"positive forward. The forward unit vector is {_vec(c,s)} in world coordinates. "
                "Find the axle midpoint velocity and yaw rate, positive counterclockwise in a right-handed plane.")
        l, r = radius*left, radius*right
        v, w = (l+r)/2, (r-l)/track
        x, y = v*c, v*s
        forward = c*x + s*y
        _check(c*y == s*x and forward-w*track/2 == l and forward+w*track/2 == r, method)
        add(f"Multiply each angular rate by the wheel radius. The left and right rolling speeds are {l} and {r} m/s.")
        add(f"Rotation contributes opposite speeds at the two wheels. Their mean gives the forward speed {v} m/s.")
        add(f"The right speed minus the left speed is {r-l} m/s. Dividing by the track width gives {w} rad/s.")
        add(f"The no-slip constraint removes lateral motion. Scaling the forward vector by {v} gives {_vec(x,y)} m/s.")

    elif method == "arm_jacobian":
        a, b = F(ri(2, 16), 10), F(ri(2, 16), 10)
        c, s = _heading(rng)
        x, y = F(signed(), 10), F(signed(), 10)
        task = (f"A planar two-link drawing arm has lengths {a} and {b} m. The first link points along "
                f"e = {_vec(c,s)}. The relative elbow angle is +90 degrees counterclockwise. "
                f"Find the base and relative elbow angular rates in rad/s for tip velocity {_vec(x,y)} m/s. "
                "Take counterclockwise rates as positive.")
        t, n = x*c+y*s, -x*s+y*c
        base = n/a
        elbow = -t/b-base
        rx, ry = a*c-b*s, a*s+b*c
        _check(-ry*base-b*c*elbow == x and rx*base-b*s*elbow == y, method)
        add(f"Rotate e counterclockwise through a right angle to get the second direction n = {_vec(-s,c)}.")
        add(f"Project the target onto e and n. The components are {t} and {n} m/s.")
        add(f"Only the first link contributes along n, giving the base rate ({n})/({a}) = {base}.")
        add(f"Relative to the elbow, the tip velocity is −({b}) times the second link's absolute angular rate times e. The absolute rate is therefore {-t/b} rad/s. Subtract the base rate to get the relative elbow rate {elbow} rad/s.")

    elif method == "virtual_work":
        x, y, u, v = [F(signed(), 10) for _ in range(4)]
        fx, fy = signed(), signed()
        m = F(signed(), 10)
        task = (f"A planar manipulator has two revolute joints. Vectors from joint 1 and joint 2 to "
                f"the tool are {_vec(x,y)} and {_vec(u,v)} m in the same frame. The tool must exert "
                f"force {_vec(fx,fy)} N and couple {m} N m. Ignore weight and friction. "
                "Find the required static joint torques, positive counterclockwise.")
        if (x,y) == (u,v):
            return None
        tau, sigma = x*fy-y*fx+m, u*fy-v*fx+m
        for i, j in [(1, 1), (-2, 3)]:
            _check(i*tau + j*sigma == fx*(-i*y-j*v) + fy*(i*x+j*u) + m*(i+j), method)
        add("Use virtual work. A unit angular rate at either joint alone gives the tool an instantaneous velocity perpendicular to its lever arm and a unit angular rate.")
        add(f"The moment of the force about joint 1 is ({x})({fy}) − ({y})({fx}) = {tau-m} N m.")
        add(f"About joint 2 the same force gives ({u})({fy}) − ({v})({fx}) = {sigma-m} N m.")
        add(f"The applied couple contributes equally about either origin. Adding {m} to each gives the torque pair {_vec(tau,sigma)} N m.")

    elif method == "redundant_rates":
        a, b, c, x, y = [signed() for _ in range(5)]
        task = (f"In scaled coordinates a redundant robot has velocity Jacobian with rows "
                f"{_vec(a,0,b)} and {_vec(0,a,c)}. Find the minimum Euclidean norm actuator rate "
                f"that produces task velocity {_vec(x,y)}.")
        den = a*a+b*b+c*c
        t = F(b*x+c*y,den)
        u, v = (x-b*t)/a, (y-c*t)/a
        _check(a*u+b*t == x and a*v+c*t == y and -b*u-c*v+a*t == 0, method)
        add(f"Let t be the third rate. The first two rates must be ({x} − ({b})t)/({a}) and ({y} − ({c})t)/({a}).")
        add(f"Multiply the squared norm by {a*a} to clear denominators. Its quadratic coefficient is {den} and its linear coefficient is {-2*(b*x+c*y)}.")
        add(f"The quadratic opens upward. Setting its derivative to zero gives {2*den}t = {2*(b*x+c*y)}, so t = {t}.")
        add(f"Back substitution gives {_vec(u,v,t)}. Its inner product with the null direction {_vec(-b,-c,a)} vanishes, so any nonzero null displacement increases the norm.")

    elif method == "kalman_position":
        x, v, innovation = signed(), signed(), signed()
        a, h = ri(2, 22), signed()
        p, q, r = a*a, a*h, h*h+ri(1, 15)
        noise = ri(2, 26)
        task = (f"A robot tracks position and velocity with Gaussian prior mean {_vec(x,v)} and covariance "
                f"rows {_vec(p,q)}, {_vec(q,r)}. Its position measurement is {x+innovation} with independent "
                f"zero-mean Gaussian error of variance {noise}. Find the posterior mean and covariance.")
        S = p+noise
        g, k = F(p,S), F(q,S)
        y, w = x+g*innovation, v+k*innovation
        P, Q, R = p-g*p, q-g*q, r-k*q
        # Verify with the information form, using the determinant of the prior.
        d = p*r-q*q
        A, B, C = F(r,d)+F(1,noise), F(-q,d), F(p,d)
        _check(d > 0 and A*P+B*Q == B*Q+C*R == 1 and A*Q+B*R == B*P+C*Q == 0, method)
        _check(A*(y-x)+B*(w-v) == F(innovation,noise) and B*(y-x)+C*(w-v) == 0, method)
        add(f"The predicted measurement is {x}. The innovation is {innovation}, with variance {p} + {noise} = {S}.")
        add(f"Divide the first covariance column by {S} to get the Kalman gain {_vec(g,k)}.")
        add(f"Add the innovation times this gain to the prior mean. The updated position and velocity are {_vec(y,w)}.")
        add(f"Subtract the outer product of the gain and the prior first row. The posterior covariance has rows {_vec(P,Q)} and {_vec(Q,R)}.")

    elif method == "correlated_fusion":
        a, b = ri(3, 25), ri(3, 25)
        c = ri(1,min(a,b)-1)*rng.choice((-1,1))
        x, y = rng.sample(range(-30,31),2)
        task = (f"Two unbiased sensors observe the same displacement and report {x} and {y} mm. "
                f"The error variances are {a} and {b} square mm and the covariance is {c} square mm. "
                "Find the minimum-variance linear unbiased estimate and its variance.")
        d = a+b-2*c
        w = F(b-c,d)
        z = w*x+(1-w)*y
        variance = F(a*b-c*c,d)
        _check(a*w+c*(1-w) == c*w+b*(1-w) == variance > 0, method)
        _check((b-c)*x+(a-c)*y == z*d, method)
        add("Unbiasedness for every displacement requires weights w and 1 − w.")
        add(f"Include the cross term. The variance is {a}w² + {b}(1 − w)² + ({2*c})w(1 − w).")
        add(f"The second derivative is {2*d}, which is positive. The first derivative vanishes at w = {b-c}/{d} = {w}.")
        add(f"The weighted reading is ({w})({x}) + ({1-w})({y}) = {z} mm. Substituting the weights into the variance gives {variance} square mm.")

    elif method == "finite_horizon_lqr":
        a, b = F(ri(1,6),3), F(ri(1,5),2)
        x, q, r, p = signed(), ri(1,10), ri(1,10), ri(1,10)
        task = (f"A scalar robot axis follows x(k+1) = ({a})x(k) + ({b})u(k). Starting from x(0) = {x}, "
                f"minimize the sum of {q}x(k)² + {r}u(k)² for k = 0, 1 plus {p}x(2)². "
                "Find both unconstrained inputs and the minimum cost.")
        k1 = p*a*b/(r+p*b*b)
        p1 = q+p*a*a*r/(r+p*b*b)
        k0 = p1*a*b/(r+p1*b*b)
        u = -k0*x
        y = a*x+b*u
        v = -k1*y
        z = a*y+b*v
        cost = (q+p1*a*a*r/(r+p1*b*b))*x*x
        _check(r*u+q*b*y+p*a*b*z == 0 and r*v+p*b*z == 0, method)
        _check(cost == q*(x*x+y*y)+r*(u*u+v*v)+p*z*z, method)
        add("Work backward. With next-state cost P times the state squared, completing the square gives gain Pab/(r + Pb²), where a and b are the dynamics coefficients and r is the input weight.")
        add(f"At the last decision P = {p}, giving gain {k1}. The remaining state weight q + Pa²r/(r + Pb²) is {p1}, including the current state penalty q.")
        add(f"Use that weight for the first decision. The gain is {k0}, so the first input is {u} and the next state is {y}.")
        add(f"The second input is −({k1})({y}) = {v}, giving terminal state {z}. Summing both stage costs and the terminal cost yields {cost}.")

    elif method == "sampled_poles":
        T = F(ri(1,50),100)
        a, b = sorted(F(i,20) for i in rng.sample(range(-19,20),2))
        task = (f"A discrete robot model has position update x⁺ = x + Tv and velocity update "
                f"v⁺ = v + Tu with T = {T}. Under u = −Kx x − Kv v, select gains for poles {a} and {b}. "
                "Is the resulting linear model asymptotically stable?")
        kv = (2-a-b)/T
        kx = (1-a)*(1-b)/(T*T)
        for pole in (a,b):
            vel = (pole-1)/T
            _check(1+T*vel == pole and vel-T*(kx+kv*vel) == pole*vel and abs(pole)<1, method)
        add(f"The closed-loop rows are (1, T) and (−T Kx, 1 − T Kv). The trace must equal the sum of the poles, {a+b}.")
        add(f"Solving 2 − T Kv = {a+b} gives Kv = {kv}.")
        add(f"The determinant is 1 − T Kv + T² Kx. Set it equal to the pole product {a*b}, giving Kx = {kx}.")
        add(f"The spectral radius is {max(abs(a),abs(b))}, strictly below one. Every initial state of this linear model converges to zero.")

    elif method == "impedance_tuning":
        mass, stiffness, drag = ri(2,26),ri(1,70),ri(1,35)
        a, b = sorted(rng.sample(range(2,23),2))
        kp, kd = mass*a*b-stiffness, mass*(a+b)-drag
        if min(kp,kd)<=0:
            return None
        task = (f"A laboratory translation stage obeys {mass}x″ + {drag}x′ + {stiffness}x = u in SI units. "
                f"Find positive gains for u = −Kp x − Kd x′ so that the two decay modes are exp(−{a}t) and exp(−{b}t).")
        for pole in (-a,-b):
            _check(mass*pole**2+(drag+kd)*pole+stiffness+kp == 0, method)
        add(f"Move the feedback terms to the left. The effective damping is {drag} + Kd and the effective stiffness is {stiffness} + Kp.")
        add(f"Keep the mass coefficient fixed. The required characteristic polynomial is {mass}(s + {a})(s + {b}).")
        add(f"The linear coefficient is {mass*(a+b)}. Subtracting the mechanical damping gives Kd = {kd} N s/m.")
        add(f"The constant coefficient is {mass*a*b}. Subtracting the original stiffness gives Kp = {kp} N/m.")

    elif method == "minimum_jerk":
        start,end = rng.sample(range(-50,51),2)
        T = ri(2,15)
        t = ri(1,T-1)
        s = F(t,T)
        travel = end-start
        task = (f"A camera carriage moves from {start} to {end} cm in {T} s. Choose a polynomial of degree "
                f"at most five with zero velocity and acceleration at both endpoints. Find the position "
                f"and velocity at t = {t} s.")
        x = start+travel*(10*s**3-15*s**4+6*s**5)
        v = F(30*travel,T)*s*s*(1-s)**2
        _check(x == start+travel*(s**5+5*s**4*(1-s)+10*s**3*(1-s)**2), method)
        _check(v*T == travel*(30*s**2-60*s**3+30*s**4), method)
        add(f"Normalize time by s = t/{T}. Write position as {start} + ({travel})f(s) with f(0) = 0 and f(1) = 1.")
        add("The derivative f′ is at most quartic and must have double zeros at 0 and 1. It equals a constant times s²(1 − s)².")
        add("The integral of s²(1 − s)² from 0 to 1 is 1/30, so the constant is 30. Integration yields f(s) = 10s³ − 15s⁴ + 6s⁵.")
        add(f"At s = {s}, the position is {x} cm. The chain rule gives velocity ({travel}/{T})f′({s}) = {v} cm/s.")

    elif method == "two_axis_inertia":
        a, b = ri(4,30),ri(4,30)
        h = ri(1,min(a,b)-1)*rng.choice((-1,1))
        x,y = signed(),signed()
        d = a*b-h*h
        v,w = F(b*x-h*y,d),F(a*y-h*x,d)
        energy = F(x*v+y*w,2)
        task = (f"At a fixed configuration the joint inertia matrix of an arm with two revolute joints has rows "
                f"{_vec(a,h)} and {_vec(h,b)}. The generalized momentum is {_vec(x,y)}. "
                "Using SI units, recover the joint rates and kinetic energy.")
        _check(a*v+h*w == x and h*v+b*w == y and d>0, method)
        _check(2*energy == a*v*v+2*h*v*w+b*w*w > 0, method)
        add(f"Momentum equals inertia times joint rate. The leading diagonal entry is positive and the determinant is {a} × {b} − ({h})² = {d}, so the inertia is positive definite.")
        add(f"The inverse swaps the diagonal entries and negates both off-diagonal entries before scaling by 1/{d}.")
        add(f"Multiplication by the momentum gives numerators {b*x-h*y} and {a*y-h*x}. The joint rates are {_vec(v,w)} rad/s.")
        add(f"Kinetic energy is half the inner product of rate and momentum. This gives [({x})({v}) + ({y})({w})]/2 = {energy} J.")

    elif method == "spring_contact":
        a,b,c = [ri(10,95) for _ in range(3)]
        d = F(ri(1,30),10)
        task = (f"A tactile probe compresses three massless linear springs in series by {d} mm in total. "
                f"Their stiffnesses are {a}, {b} and {c} N/mm. Assuming quasistatic loading from zero, "
                "determine the compressive force, each compression and total stored energy.")
        compliance = F(1,a)+F(1,b)+F(1,c)
        force = d/compliance
        ds = [force/k for k in (a,b,c)]
        energy = force*d/2
        _check(sum(ds)==d and all(k*z==force for k,z in zip((a,b,c),ds)), method)
        _check(energy == sum(k*z*z/2 for k,z in zip((a,b,c),ds)), method)
        add(f"Equilibrium makes the compressive force identical in all three springs. Their compliances add to 1/{a} + 1/{b} + 1/{c} = {compliance} mm/N.")
        add(f"Divide the total displacement by the compliance. The common force is ({d})/({compliance}) = {force} N.")
        add(f"Divide this force by each stiffness in order to get compressions {_vec(*ds)} mm. They add to {d} mm.")
        add(f"The force increases linearly from zero. The area under the force-displacement curve is ({force})({d})/2 = {energy} N mm, or {energy} mJ.")

    else:
        raise ValueError(method)
    return task, steps, method
