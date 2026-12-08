"""Exact periodic-support and orbit checks for E0066. Python standard library."""
from collections import Counter, defaultdict, deque
from itertools import combinations, combinations_with_replacement, product
from math import lcm
from random import Random


def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for i in range(total + 1):
        for tail in compositions(total - i, parts - 1):
            yield (i,) + tail


def cyclic_nodes(successor):
    """Remove all vertices of the functional graph outside directed cycles."""
    degree = Counter(successor)
    queue = deque(i for i in range(len(successor)) if not degree[i])
    while queue:
        j = successor[queue.popleft()]
        degree[j] -= 1
        if not degree[j]:
            queue.append(j)
    return {i for i in range(len(successor)) if degree[i]}


class Operator:
    """Integer numerator rows indexed by output, columns by unordered parent pair."""
    def __init__(self, rows, denom):
        self.rows = rows
        self.m = len(rows)
        self.pairs = tuple(combinations_with_replacement(range(self.m), 2))
        self.denom = denom
        assert all(len(row) == len(self.pairs) for row in rows)
        assert all(min(c) >= 0 and sum(c) == denom for c in zip(*rows))
        masks = [sum(1 << k for k, v in enumerate(col) if v) for col in zip(*rows)]
        self.support = []
        for s in range(1 << self.m):
            image = 0
            for (i, j), mask in zip(self.pairs, masks):
                if s & (1 << i) and s & (1 << j):
                    image |= mask
            self.support.append(image)
        self.recurrent = cyclic_nodes(self.support)
        families = sorted(self.recurrent)
        groups = defaultdict(list)
        targets = defaultdict(list)
        for i in range(self.m):
            groups[tuple(bool(s & (1 << i)) for s in families)].append(i)
            targets[tuple(bool(self.support[s] & (1 << i)) for s in families)].append(i)
        self.perm = list(range(self.m))
        assert groups.keys() == targets.keys()
        for signature, source in groups.items():
            target = targets[signature]
            assert len(source) == len(target)
            for i, j in zip(source, target):
                self.perm[i] = j
        for s in families:
            assert sum(1 << self.perm[i] for i in range(self.m) if s & (1 << i)) == self.support[s]

    def predicts_periodic(self, x):
        levels = defaultdict(int)
        for i, value in enumerate(x):
            if value:
                levels[value] |= 1 << i
        blocks = list(levels.values())
        return (all(b in self.recurrent for b in blocks)
                and all(a | b in self.recurrent for a, b in combinations(blocks, 2)))

    def numerator(self, x):
        weights = [x[i] * x[j] * (1 if i == j else 2) for i, j in self.pairs]
        return tuple(sum(v * w for v, w in zip(row, weights)) for row in self.rows)

    def permute(self, x):
        out = [0] * self.m
        for i, j in enumerate(self.perm):
            out[j] = x[i]
        return tuple(out)


def orbit_grid(op, grid):
    """Direct quadratic evaluation. Any change of sorted coordinates is irreversible."""
    index = {v: i for i, v in enumerate(grid)}
    sink = len(grid)
    edges = []
    for x in grid:
        den = op.denom * sum(x)
        nums = op.numerator(x)
        if sorted(nums) == [den * k for k in sorted(x)]:
            edges.append(index[tuple(k // den for k in nums)])
        else:
            edges.append(sink)
    edges.append(sink)
    cycle = cyclic_nodes(edges) - {sink}
    for i, x in enumerate(grid):
        assert op.predicts_periodic(x) == (i in cycle), (x, op.rows)
        if i in cycle:
            assert grid[edges[i]] == op.permute(x)
    return len(grid), len(cycle)


def half_grid_operators():
    # In dimension three, the minimum and maximum coordinate inequalities
    # characterize majorization. Ganikhodzhaev-Shahidi Thm 3.6 tests both.
    m = 3
    pairs = list(combinations_with_replacement(range(m), 2))
    rows = set()
    for row in product(range(3), repeat=len(pairs)):
        for s in range(1, 1 << m):
            total = sum(v * (1 if i == j else 2) for (i, j), v in zip(pairs, row)
                        if s & (1 << i) and s & (1 << j))
            if total > 2 * s.bit_count() or (s == 7 and total != 6):
                break
        else:
            rows.add(row)
    for a, b in product(sorted(rows), repeat=2):
        c = tuple(2 - x - y for x, y in zip(a, b))
        if c in rows:
            yield Operator((a, b, c), 2)


def conditioned_permutations(rng, m):
    # Convex combination of row-selected permutation maps. Reuse the permutations
    # on a random subset of coordinates to include invariant boundary faces.
    main = list(range(m))
    rng.shuffle(main)
    movable = rng.sample(range(m), rng.randint(2, m))
    denom = rng.randint(1, 4)
    families = []
    for _ in range(denom):
        rows = []
        for _ in range(m):
            p = list(main)
            shuffled = list(movable)
            rng.shuffle(shuffled)
            for i, j in zip(movable, shuffled):
                p[i] = main[j]
            rows.append(p)
        families.append(rows)
    coeffs = [[] for _ in range(m)]
    for i, j in combinations_with_replacement(range(m), 2):
        out = Counter()
        for p in families:
            out[p[i][j]] += 1
            out[p[j][i]] += 1
        for k in range(m):
            coeffs[k].append(out[k])
    return Operator(coeffs, 2 * denom)


def block_example(permutation, block):
    m, b = len(permutation), len(block)
    denom = 2 * b
    rows = [[] for _ in range(m)]
    for i, j in combinations_with_replacement(range(m), 2):
        coefficient = [0] * m
        if i in block and j in block and i != j:
            for k in block:
                coefficient[permutation[k]] = 2
        else:
            coefficient[permutation[i]] += b
            coefficient[permutation[j]] += b
        for row, v in zip(rows, coefficient):
            row.append(v)
    return Operator(rows, denom)


def period(op, x):
    start = x
    for n in range(1, 10000):
        den = op.denom * sum(x)
        q = op.numerator(x)
        assert all(i % den == 0 for i in q)
        x = tuple(i // den for i in q)
        if start == x:
            return n
    raise AssertionError("unexpected long orbit")


def main():
    print("family\tmaps\tgrid_states\tperiodic_states")
    grid = list(compositions(18, 3)) + list(compositions(11, 3))
    sums = Counter()
    for op in half_grid_operators():
        n, p = orbit_grid(op, grid)
        sums.update(maps=1, states=n, periodic=p)
    assert sums['maps'] == 378
    print("all_half_integral_m3", *sums.values(), sep="\t")
    rng = Random(120326)
    for m, denom, count in [(4, 12, 80), (5, 10, 60), (6, 9, 50)]:
        grid = list(compositions(denom, m))
        p = sum(orbit_grid(conditioned_permutations(rng, m), grid)[1] for _ in range(count))
        print(f"seeded_m{m}", count, count * len(grid), p, sep="\t")
    # A 3-cycle and a 4-cycle. Two nonlinear maps have the same common
    # period 12. Only the first realizes it by a single point.
    rotation = [1, 2, 0, 4, 5, 6, 3]
    for block in (set(range(3)), set(range(7))):
        op = block_example(rotation, block)
        grid = list(compositions(7, 7)) + list(compositions(8, 7))
        n, p = orbit_grid(op, grid)
        periods = sorted({period(op, x) for x in grid if op.predicts_periodic(x)})
        assert lcm(*periods) == 12
        assert (12 in periods) == (len(block) == 3)
        print(f"block_m7_size{len(block)}", 1, n, p, "periods=" + str(periods), sep="\t")


if __name__ == "__main__":
    main()
