"""Independent column enumeration and exact edge tests on the triangle."""
from collections import Counter
from itertools import combinations_with_replacement, product
from math import comb


PAIRS = tuple(combinations_with_replacement(range(3), 2))
COLS = tuple((i, j, 2 - i - j) for i in range(3) for j in range(3 - i))
GRID = [(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]


def boundary_ok(diag_i, mixed, diag_j):
    # Start at vertex i, move towards j up to t=1/2. Require the output
    # coordinate to be <= 1-t. Coefficients have denominator two.
    a = -diag_i + 2 * mixed - diag_j
    b = -2 + 2 * diag_i - 2 * mixed
    c = 2 - diag_i
    if c < 0 or a + 2 * b + 4 * c < 0:
        return False
    if a > 0 and 0 < -b < a:
        return 4 * a * c >= b * b
    return True


def majorizes(rows):
    # At the barycenter demand equality. On each radial line the normalized
    # displacement is affine, hence the tangent and the boundary suffice.
    for v in rows:
        d = [[v[PAIRS.index(tuple(sorted((i, j))))] for j in range(3)] for i in range(3)]
        if sum(map(sum, d)) != 6 or min(map(sum, d)) < 1:
            return False
        for i in range(3):
            for j in range(3):
                if i != j and not boundary_ok(d[i][i], d[i][j], d[j][j]):
                    return False
    return True


def direct_periodic(rows):
    # At denominator 6, a same-multiset image must again be on the grid.
    # Follow all such edges directly, without building a support table.
    next_point = {}
    for x in GRID:
        pairs = [x[i] * x[j] * (1 if i == j else 2) for i, j in PAIRS]
        nums = tuple(sum(a * b for a, b in zip(row, pairs)) for row in rows)
        if sorted(nums) == sorted(12 * v for v in x):
            next_point[x] = tuple(z // 12 for z in nums)
    periodic = set()
    for x in GRID:
        seen = set()
        y = x
        while y in next_point and y not in seen:
            seen.add(y)
            y = next_point[y]
        if x == y and x in seen:
            periodic.add(x)
    return periodic


def label(rows):
    periodic = direct_periodic(rows)
    interior = [x for x in periodic if min(x) > 0]
    ties = [(i, j) for i, j in PAIRS if i != j and all(x[i] == x[j] for x in interior)]
    if any(x[i] != x[j] for x in periodic for i, j in ties):
        return "nonuniform"
    if len(ties) == 1:
        i, j = ties[0]
        outside = 3 - i - j
        ij = PAIRS.index(tuple(sorted((i, outside))))
        # Twice the probability of the first in-block output in the mixed pair.
        # For half-integer coefficients this can only equal 0 or 1.
        k = rows[i][ij] - rows[j][ij]
        if abs(k) == 1:
            return "reciprocal"
    return "geometric"


def main():
    counts = Counter()
    tested = 0
    for cols in product(COLS, repeat=6):
        rows = list(zip(*cols))
        tested += 1
        if majorizes(rows):
            counts[label(rows)] += 1
    assert tested == comb(4, 2) ** 6 == 46656
    assert counts == {"geometric": 108, "reciprocal": 6, "nonuniform": 264}
    print("stochastic tensors tested", tested)
    print("bistochastic tensors", sum(counts.values()))
    for k in sorted(counts):
        print(k, counts[k])


if __name__ == "__main__":
    main()
