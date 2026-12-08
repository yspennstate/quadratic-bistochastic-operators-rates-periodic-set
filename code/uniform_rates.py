"""Compute the uniform-rate class using only polynomially many exact coefficient tests."""
from collections import Counter, deque
from fractions import Fraction
from itertools import combinations_with_replacement
from math import gcd
from random import Random

from periodic_supports import (block_example, conditioned_permutations, half_grid_operators,
                               Operator)


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def bit_union(masks):
    result = 0
    for mask in masks:
        result |= mask
    return result


def cyclic_classes(edges):
    """Partition a union of closed irreducible components, given successor masks."""
    todo = set(edges)
    parts = []
    while todo:
        i = min(todo)
        distance = {i: 0}
        queue = deque([i])
        period = 0
        while queue:
            v = queue.popleft()
            for w in indices(edges[v]):
                if w not in distance:
                    distance[w] = distance[v] + 1
                    queue.append(w)
                period = gcd(period, distance[v] + 1 - distance[w])
        assert period > 0
        todo.difference_update(distance)
        for residue in range(period):
            parts.append(sum(1 << w for w, d in distance.items() if d % period == residue))
    return sorted(parts)


class Tensor:
    def __init__(self, rows, denominator):
        self.m = len(rows)
        self.denom = denominator
        self.full = (1 << self.m) - 1
        self.coeff = {}
        self.masks = {}
        for (i, j), col in zip(combinations_with_replacement(range(self.m), 2), zip(*rows)):
            assert min(col) >= 0 and sum(col) == denominator
            self.coeff[i, j] = self.coeff[j, i] = col
            self.masks[i, j] = self.masks[j, i] = sum(1 << k for k, v in enumerate(col) if v)

    def support(self, left, right):
        return bit_union(self.masks[i, j] for i in indices(left) for j in indices(right))

    def face_edges(self, source, target):
        output = {}
        for i in indices(source):
            col = {k: 2 * sum(self.coeff[i, j][k] for j in indices(source)) - self.denom
                   for k in indices(target)}
            assert min(col.values()) >= 0 and sum(col.values()) == source.bit_count() * self.denom
            output[i] = sum(1 << k for k in col if col[k] > 0)
        return output

    def classify(self):
        edges = self.face_edges(self.full, self.full)
        parts = cyclic_classes(edges)
        nxt = {b: bit_union(edges[i] for i in indices(b)) for b in parts}
        assert set(nxt.values()) == set(parts)

        def fills(b, external):
            # external=0 uses the nonlinear pure part; otherwise use the
            # individual outside part as the uniform external population.
            for i in indices(b):
                current = 1 << i
                active, other = b, external
                for _ in range((b.bit_count() - 1) ** 2 + 1):
                    while True:
                        parents = other or current
                        current = self.support(current, parents) & nxt[active]
                        active = nxt[active]
                        other = nxt[other] if other else 0
                        if (active, other) == (b, external):
                            break
                    if current == b:
                        break
                if current != b:
                    return False
            return True

        if any(not fills(b, 0) for b in parts):
            return "nonuniform"
        if any(not fills(b, c) for b in parts for c in parts if b != c):
            return "reciprocal"
        return "geometric"


def split_parts(op, s):
    tests = [c for c in op.recurrent if c & s == c and s ^ c in op.recurrent]
    groups = {}
    for i in indices(s):
        signature = tuple(bool(c & (1 << i)) for c in tests)
        groups[signature] = groups.get(signature, 0) | (1 << i)
    return sorted(groups.values())


def check_faces(op, t):
    """Compare the two periodic partitions and verify every mass polynomial."""
    for s in sorted(op.recurrent - {0}):
        paths = {i: 1 << i for i in indices(s)}
        active = s
        while True:
            target = op.support[active]
            edges = t.face_edges(active, target)
            paths = {i: bit_union(edges[j] for j in indices(v)) for i, v in paths.items()}
            active = target
            if active == s:
                break
        parts = split_parts(op, s)
        assert cyclic_classes(paths) == parts
        for b in parts:
            target = op.support[b]
            for i, j in combinations_with_replacement(indices(s), 2):
                twice_target = 2 * sum(t.coeff[i, j][k] for k in indices(target))
                sources = ((b >> i) & 1) + ((b >> j) & 1)
                assert twice_target == sources * op.denom
    return len(op.recurrent) - 1


def audit_family(name, ops):
    counts = Counter()
    faces = 0
    for op in ops:
        tensor = Tensor(op.rows, op.denom)
        classification = tensor.classify()
        counts[classification] += 1
        parts = split_parts(op, tensor.full)
        continuous = all(all(not (b & s) or b & s == b for b in parts) for s in op.recurrent)
        assert continuous == (classification != "nonuniform")
        faces += check_faces(op, tensor)
    print(name, sum(counts.values()), faces,
          *(counts[key] for key in ("geometric", "reciprocal", "nonuniform")), sep="\t")


def rare_part(rotation_weight):
    # Types 0,1,2 form a part. Two parents inside it yield the uniform law;
    # cross-pair influence on it is eta times rotation plus (1-eta) times averaging.
    eta = Fraction(rotation_weight)
    rows = [[] for _ in range(4)]
    for i, j in combinations_with_replacement(range(4), 2):
        if j < 3:
            col = [Fraction(1, 3)] * 3 + [0]
        elif i < 3:
            col = [(1 - eta) / 6] * 3 + [Fraction(1, 2)]
            col[(i + 1) % 3] += eta / 2
        else:
            col = [0, 0, 0, 1]
        for row, v in zip(rows, col):
            row.append(int(v * 12))
    return Operator(rows, 12)


def check_worst_inputs():
    print("eta\tclass\texact_trajectories\tlast_n\tn_times_max_error")
    for eta in (Fraction(1), Fraction(1, 2)):
        op = rare_part(eta)
        label = Tensor(op.rows, op.denom).classify()
        assert label == ("reciprocal" if eta == 1 else "geometric")
        for n in (1, 2, 5, 11, 24):
            s = Fraction(1, n + 1)
            x = (s, 0, 0, 1 - s)
            for k in range(1, n + 1):
                x = tuple(v / op.denom for v in op.numerator(x))
                expected = sum((z - s / 3) ** 2 for z in x[:3])
                assert expected == Fraction(2, 3) * s ** 2 * (eta * (1 - s)) ** (2 * k)
        print(eta, label, 5, n, float(n * expected ** 0.5), sep="\t")


def alternating_example(kernels):
    # Two three-type parts exchange places; type 6 is fixed. K is supplied
    # in source-by-target order with row sum two (entries are half-units).
    rows = [[] for _ in range(7)]
    for i, j in combinations_with_replacement(range(7), 2):
        col = [0] * 7
        for source, other in ((i, j), (j, i)):
            if source == 6:
                col[6] += 6
            else:
                phase = source // 3
                start = 3 * (1 - phase)
                weights = kernels[phase][source % 3] if other == 6 else (0, 0, 0)
                for k in range(3):
                    col[start + k] += 3 * weights[k] if other == 6 else 2
        for row, v in zip(rows, col):
            row.append(v)
    return Operator(rows, 12)


def alternating_checks():
    average_first = ((1, 1, 0), (1, 1, 0), (0, 0, 2))
    average_last = ((2, 0, 0), (0, 1, 1), (0, 1, 1))
    interchange = ((0, 2, 0), (1, 0, 1), (1, 0, 1))
    transpose = tuple(zip(*interchange))
    print("alternating_channels\tindividual_primitive\treturn_rate_class")
    for ks, expected in [((average_first, average_last), "geometric"),
                         ((interchange, transpose), "reciprocal")]:
        op = alternating_example(ks)
        t = Tensor(op.rows, op.denom)
        individual = []
        for kernel in ks:
            positive = True
            for i in range(3):
                support = {i}
                for _ in range(5):
                    support = {j for v in support for j in range(3) if kernel[v][j]}
                positive &= len(support) == 3
            individual.append(positive)
        label = t.classify()
        assert label == expected
        assert individual == [expected == "reciprocal"] * 2
        check_faces(op, t)
        print("two_three_type_parts", individual, label, sep="\t")


def main():
    print("family\tmaps\trecurrent_faces\tgeometric\treciprocal\tnonuniform")
    audit_family("half_integral_m3", half_grid_operators())
    rng = Random(41212)
    for m in (4, 5, 6):
        audit_family(f"held_out_m{m}", (conditioned_permutations(rng, m) for _ in range(72)))
    rotation = [1, 2, 0, 4, 5, 6, 3]
    audit_family("block_m7", (block_example(rotation, set(range(b))) for b in (3, 7)))
    check_worst_inputs()
    alternating_checks()


if __name__ == "__main__":
    main()
