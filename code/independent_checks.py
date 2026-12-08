"""Independent checks of three explicit examples in the paper (standard library only).

1. The m = 3 example V(x) = (1 - s/2) x + (s/2) tau x, s = x1 + x2, tau = (12):
   the worst Euclidean phase error at time n equals n^n / (sqrt(2) (n+1)^(n+1)).
   We evaluate the error exactly (rationals) at the claimed maximiser and on a grid of
   boundary inputs (s, 0, 1-s), and confirm that no grid input exceeds the formula.
2. The interior example pi o U with U(x) = (1 - x1) x + x1 (12)x and pi fixing 1, 2 and
   acting on {3,...,7} as a 2-cycle times a 3-cycle: a positive point of period 6 = g(5).
3. The closed-simplex example sigma o W with sigma = (123)(4567) and averaging on the
   3-cycle: a boundary point of period 12 = g(7).
For 2 and 3 we also test majorisation V(x) < x at random rational points.
"""
from fractions import Fraction as Fr
from math import e, sqrt
from random import Random


def worst_error_formula(n):
    # n^n / (sqrt 2 (n+1)^(n+1)) = (1 - 1/(n+1))^n / (sqrt 2 (n+1))
    return (1 - 1 / (n + 1)) ** n / (sqrt(2) * (n + 1))


def example_three(x):
    s = x[0] + x[1]
    tx = (x[1], x[0], x[2])
    return tuple((1 - s / 2) * a + (s / 2) * b for a, b in zip(x, tx))


def phase_error_sq(x, n):
    y = x
    for _ in range(n):
        y = example_three(y)
    mean = (x[0] + x[1]) / 2
    return (y[0] - mean) ** 2 + (y[1] - mean) ** 2


def majorized(y, x):
    ys, xs = sorted(y, reverse=True), sorted(x, reverse=True)
    acc_y = acc_x = 0
    for a, b in zip(ys, xs):
        acc_y += a
        acc_x += b
        if acc_y > acc_x:
            return False
    return acc_y == acc_x


def U(x):
    # (1 - x1) x + x1 * (x with coordinates 1 and 2 exchanged)
    t = (x[1], x[0]) + tuple(x[2:])
    return tuple((1 - x[0]) * a + x[0] * b for a, b in zip(x, t))


def permute(perm, x):
    # (pi x)_{pi(i)} = x_i
    y = [None] * len(x)
    for i, v in enumerate(x):
        y[perm[i]] = v
    return tuple(y)


def W(x, block):
    s = sum(x[i] for i in block)
    sq = sum(x[i] ** 2 for i in block)
    b = len(block)
    return tuple((1 - s) * v + v * v + (s * s - sq) / b if i in block else v
                 for i, v in enumerate(x))


def period(f, x, limit=1000):
    y = f(x)
    for n in range(1, limit):
        if y == x:
            return n
        y = f(y)
    return None


def random_point(rng, m, den=60):
    cuts = sorted(rng.randint(0, den) for _ in range(m - 1))
    parts = [b - a for a, b in zip([0] + cuts, cuts + [den])]
    return tuple(Fr(p, den) for p in parts)


def main():
    print("check\tn_or_case\tvalue\texpected\tagree")
    for n in (1, 2, 5, 20, 80):
        star = (Fr(1, n + 1), Fr(0), Fr(n, n + 1))
        at_star = float(phase_error_sq(star, n)) ** 0.5
        grid_max = max(float(phase_error_sq((Fr(k, 400), Fr(0), 1 - Fr(k, 400)), n)) ** 0.5
                       for k in range(401))
        f = worst_error_formula(n)
        ok = abs(at_star - f) < 1e-12 and grid_max <= f + 1e-12
        print("sharp_example_worst_error", n, f"{at_star:.12g}", f"{f:.12g}", ok, sep="\t")
    print("sharp_example_n_times_error", 10 ** 6,
          f"{10 ** 6 * worst_error_formula(10 ** 6):.9f}", f"{1 / (e * sqrt(2)):.9f}",
          abs(10 ** 6 * worst_error_formula(10 ** 6) - 1 / (e * sqrt(2))) < 1e-6, sep="\t")

    rng = Random(20261208)
    # interior example, m = 7, coordinates 0..6; pi fixes 0, 1; (2 3)(4 5 6)
    pi = [0, 1, 3, 2, 5, 6, 4]
    V = lambda x: permute(pi, U(x))
    x = (Fr(1, 10), Fr(1, 10), Fr(2, 10), Fr(1, 20), Fr(3, 20), Fr(1, 4), Fr(7, 20))
    x = tuple(v / sum(x) for v in x)
    x = (x[0], x[0]) + x[2:]
    x = tuple(v / sum(x) for v in x)
    p = period(V, x)
    print("interior_example_period", "m=7", p, 6, p == 6, sep="\t")
    ok = all(majorized(V(y), y) for y in (random_point(rng, 7) for _ in range(2000)))
    print("interior_example_majorization", "2000 random", ok, True, ok, sep="\t")

    # closed simplex example, sigma = (0 1 2)(3 4 5 6), averaging on block {0,1,2}
    sigma = [1, 2, 0, 4, 5, 6, 3]
    block = {0, 1, 2}
    V2 = lambda x: permute(sigma, W(x, block))
    x = (Fr(1, 3), Fr(0), Fr(0), Fr(2, 3), Fr(0), Fr(0), Fr(0))
    p = period(V2, x)
    print("closed_example_period", "m=7", p, 12, p == 12, sep="\t")
    ok = all(majorized(V2(y), y) for y in (random_point(rng, 7) for _ in range(2000)))
    print("closed_example_majorization", "2000 random", ok, True, ok, sep="\t")
    mid = (Fr(1, 2), Fr(1, 2), Fr(0), Fr(0), Fr(0), Fr(0), Fr(0))
    print("closed_example_nonlinear", "W(midpoint)[2]", W(mid, block)[2], "1/6", W(mid, block)[2] == Fr(1, 6),
          sep="\t")


if __name__ == "__main__":
    main()
