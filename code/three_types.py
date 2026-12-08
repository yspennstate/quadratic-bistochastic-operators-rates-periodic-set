"""Check the three-type constants and the exact six half-integral exceptions."""
from collections import Counter
from fractions import Fraction as F
from math import e, exp, sqrt

from periodic_supports import half_grid_operators, Operator
from uniform_rates import Tensor, indices, split_parts


def parameters(op):
    tensor = Tensor(op.rows, op.denom)
    pair = next(b for b in split_parts(op, 7) if b.bit_count() == 2)
    left, right = indices(pair)
    outside, = indices(7 ^ pair)

    def diff(i, j):
        return F(tensor.coeff[i, j][left] - tensor.coeff[i, j][right], op.denom)

    a = (diff(left, left) - diff(right, right)) / 2
    b = (diff(left, left) + diff(right, right)) / 2
    k = 2 * diff(left, outside)
    assert diff(left, right) == -b and 2 * diff(right, outside) == -k
    return a, b, k


def example(a, b, k):
    p = ((1 + a + b) / 2, (1 - b) / 2, (1 - a + b) / 2)
    left = (1 + k) / F(4)
    right = (1 - k) / F(4)
    cols = [(p[0], 1 - p[0], 0), (p[1], 1 - p[1], 0), (left, right, F(1, 2)),
            (p[2], 1 - p[2], 0), (right, left, F(1, 2)), (0, 0, 1)]
    assert all((8 * v).denominator == 1 for col in cols for v in col)
    return Operator(tuple(tuple(int(8 * v) for v in row) for row in zip(*cols)), 8)


def peak(a, b, k):
    if k == -1:
        return 1 / (1 + a), 1 / (sqrt(2) * e * (1 + a))
    rate = 1 - a
    d = abs(b) / rate
    # Find the unique positive root of the stationarity equation, without
    # importing Lambert W. Check the original objective at this root as well.
    low, high = 1.0, 2.0
    while (high - 1) * exp(high) < d / (1 - d):
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        if (middle - 1) * exp(middle) < d / (1 - d):
            low = middle
        else:
            high = middle
    tau = (low + high) / (2 * rate)
    val = tau / (sqrt(2) * ((1 - d) * exp(rate * tau) + d))
    return tau, val


def scaled_error(n, tau, a, b, k, sign):
    s = tau / n
    z = float(sign)
    for _ in range(n):
        z = ((1 - s) * k + s * (a + b * z)) * z
    return tau * abs(z) / sqrt(2)


def main():
    types = Counter(parameters(op) for op in half_grid_operators()
                    if Tensor(op.rows, op.denom).classify() == "reciprocal")
    assert types == {(0, 0, 1): 3, (0, 0, -1): 3}
    print("half-integral reciprocal maps: 3 external identity, 3 transposition, all a=b=0")
    a, b = F(1, 4), F(1, 2)
    print("channel\tn\toptimal_tau_limit\tn_error_at_tau\tlimit\tabs_difference")
    for k in (1, -1):
        op = example(a, b, k)
        assert parameters(op) == (a, b, k)
        assert Tensor(op.rows, op.denom).classify() == "reciprocal"
        for s in (F(1, 9), F(2, 3), F(1)):
            for z in (F(-1), F(-1, 4), F(2, 5), F(1)):
                x = (s * (1 + z) / 2, s * (1 - z) / 2, 1 - s)
                for _ in range(5):
                    x = tuple(v / op.denom for v in op.numerator(x))
                    z = (1 - s) * k * z + s * (a * z + b * z * z)
                    assert x == (s * (1 + z) / 2, s * (1 - z) / 2, 1 - s)
        tau, limit = peak(float(a), float(b), k)
        for n in (63, 512, 4097, 32768, 262145):
            value = max(scaled_error(n, tau, float(a), float(b), k, sign) for sign in (-1, 1))
            print(k, n, f"{tau:.10f}", f"{value:.10f}", f"{limit:.10f}",
                  f"{abs(value - limit):.3g}", sep="\t")
        assert abs(value - limit) < 2e-6


if __name__ == "__main__":
    main()
