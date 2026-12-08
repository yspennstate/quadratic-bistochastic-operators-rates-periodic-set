"""Check the predictions and bounds with exact fractions on nonlinear examples."""
from fractions import Fraction as F


def unit(n, i):
    return [F(int(i == j)) for j in range(n)]


def scaled_sum(a, v, b, w):
    return [a * x + b * y for x, y in zip(v, w)]


def matrix_columns(fn, size):
    # Recover the tangent matrix from exact polynomial values by a central
    # difference. Unlike coefficient extraction, this uses no tensor formula.
    c = [F(1, size)] * size
    h = F(1, size)
    columns = []
    for i in range(size):
        d = unit(size, i)
        plus = fn(scaled_sum(1 - h, c, h, d))
        minus = fn(scaled_sum(1 + h, c, -h, d))
        columns.append([v + (p - m) / (2 * h) for v, p, m in zip(c, plus, minus)])
    assert all(min(col) >= 0 and sum(col) == 1 for col in columns)
    assert all(sum(row) == 1 for row in zip(*columns))
    return columns


def mass_transfer(v, destinations):
    out = [F(0)] * len(v)
    for i, j in enumerate(destinations):
        out[j] += v[i]
    return out


def nonlinear_blocks(v):
    u = sum(v[::2])
    straight = mass_transfer(v, [2, 3, 4, 5, 0, 1])
    crossed = mass_transfer(v, [3, 2, 5, 4, 1, 0])
    return scaled_sum(1 - u, straight, u, crossed)


def convolution(v):
    # The law of 1+X+Y on the cyclic group, with X,Y independent of law v.
    size = len(v)
    out = [F(0)] * size
    for i, x in enumerate(v):
        for j, y in enumerate(v):
            out[(1 + i + j) % size] += x * y
    return out


def support(v):
    return tuple(i for i, mass in enumerate(v) if mass)


def squared_error(v, w):
    return sum((x - y) ** 2 for x, y in zip(v, w))


def restrict(fn, size, inputs, outputs):
    def active_map(v):
        full = [F(0)] * size
        for i, mass in zip(inputs, v):
            full[i] = mass
        nxt = fn(full)
        assert sum(nxt[i] for i in outputs) == 1
        return [nxt[i] for i in outputs]
    return active_map


def test_blocks():
    x = [F(i, 24) for i in (5, 1, 4, 2, 9, 3)]
    groups = [x[i] + x[i + 1] for i in (0, 2, 4)]
    c = [v / 2 for v in groups for _ in range(2)]
    cols = matrix_columns(nonlinear_blocks, len(x))
    for i, col in enumerate(cols):
        j = ((i // 2 + 1) % 3) * 2
        assert set(support(col)) == {j, j + 1} and col[j] == F(1, 2)
    # A^3 is projection onto the class means here, so sigma = 0.
    delta = 6 * min(x)
    initial = squared_error(x, c)
    for n in range(9):
        err = squared_error(x, c)
        assert err <= (1 - delta ** 3) ** (n // 3) * initial
        assert [sum(x[i:i + 2]) for i in (0, 2, 4)] == [2 * c[i] for i in (0, 2, 4)]
        print("three_pair_classes", n, support(x), f"{float(err):.8g}", sep="\t")
        x = nonlinear_blocks(x)
        c = c[-2:] + c[:-2]


def test_coset(size, indices, masses, entrance):
    x = [F(0)] * size
    for i, value in zip(indices, masses):
        x[i] = value
    columns = matrix_columns(convolution, size)
    assert all(v == F(1, size) for col in columns for v in col)
    for _ in range(entrance):
        x = convolution(x)
    inputs = support(x)
    delta = len(inputs) * min(x[i] for i in inputs)
    err0 = None
    for n in range(9):
        inputs = support(x)
        y = convolution(x)
        outputs = support(y)
        assert len(inputs) == len(outputs)
        # Uniform measure on a coset is carried to uniform on its successor.
        target = [F(int(i in inputs), len(inputs)) for i in range(size)]
        assert convolution(target) == [F(int(i in outputs), len(outputs)) for i in range(size)]
        cols = matrix_columns(restrict(convolution, size, inputs, outputs), len(inputs))
        assert all(v == F(1, len(inputs)) for col in cols for v in col)
        err = squared_error(x, target)
        err0 = err if n == 0 else err0
        # Each block already annihilates within-class deviations in one step.
        assert err <= (1 - delta) ** n * err0
        print(f"coset_{indices}", n + entrance, inputs, f"{float(err):.8g}", sep="\t")
        x = y


if __name__ == "__main__":
    print("map\tstep\tsupport\tsquared_error")
    test_blocks()
    test_coset(6, [0, 3], [F(3, 4), F(1, 4)], 0)
    test_coset(6, [0, 2], [F(2, 3), F(1, 3)], 1)
    test_coset(3, [0], [F(1)], 0)
