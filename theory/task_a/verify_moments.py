"""Exhaust short paths using rational arithmetic. Run with Python 3 and NumPy."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import exp, log, log1p, prod

import numpy as np


def paths(rows, start, horizon, survival):
    """Yield probability, proposed slot indices (-1 means halt), and (vertex, load) deposits."""
    def visit(vertex, weight, probability, choices, deposits):
        deposits = deposits + [(vertex, weight)]
        missing = horizon + 1 - len(deposits)
        if not missing or not rows[vertex]:
            yield probability, choices, deposits + [(-1, 0)] * missing
            return
        if survival < 1:
            yield probability * (1 - survival), choices + [-1], deposits + [(-1, 0)] * missing
        proposal = survival / len(rows[vertex])
        for slot, (neighbor, value) in enumerate(rows[vertex]):
            yield from visit(neighbor, weight * value / proposal, probability * proposal,
                             choices + [slot], deposits)

    yield from visit(start, Q(1), Q(1), [], [])


def check_prefixes(rows, survival, horizon):
    n = len(rows)
    power = {}
    for order in range(1, 5):
        transfer = np.zeros((n, n), dtype=object)
        for source, slots in enumerate(rows):
            for dest, value in slots:
                proposal = survival / len(slots)
                transfer[source, dest] += value ** order / proposal ** (order - 1)
        for length in range(horizon + 1):
            power[order, length] = np.linalg.matrix_power(transfer, length)

    checked = 0
    for start in range(n):
        outcomes = list(paths(rows, start, horizon, survival))
        assert sum(p for p, _, _ in outcomes) == 1
        for order in range(1, 5):
            for times in combinations_with_replacement(range(horizon + 1), order):
                exact = defaultdict(Q)
                for probability, _, deposits in outcomes:
                    vertices, weights = zip(*(deposits[t] for t in times))
                    if -1 not in vertices:
                        exact[vertices] += probability * prod(weights)
                for vertices in product(range(n), repeat=order):
                    expected = 1
                    source, previous = start, 0
                    for index, (time, vertex) in enumerate(zip(times, vertices)):
                        expected *= power[order - index, time - previous][source, vertex]
                        source, previous = vertex, time
                    assert exact[vertices] == expected, (start, times, vertices)
                    checked += 1
    return checked


def row_law(rows, start, walks):
    """Full W-walk distribution for the two-vertex example with root f(z)=z."""
    single = []
    for probability, _, deposits in paths(rows, start, 1, Q(1, 2)):
        vertex, weight = deposits[1]
        single.append((probability, tuple(weight if vertex == j else 0 for j in range(2))))
    law = defaultdict(Q)
    for outcomes in product(single, repeat=walks):
        probabilities, features = zip(*outcomes)
        average = tuple(sum(values, Q(0)) / walks for values in zip(*features))
        law[average] += prod(probabilities)
    return law


def check_gram_and_gp():
    rows = [[(0, 1), (1, -1)], [(0, -1), (1, 1)]]
    for walks in (1, 2, 3):
        first, second = row_law(rows, 0, walks), row_law(rows, 1, walks)
        diag = cross = diag2 = cross2 = mean = variance = Q(0)
        for x, px in first.items():
            for y, py in second.items():
                p = px * py
                a, b = sum(v*v for v in x), sum(v*v for v in y)
                k = sum(v*w for v, w in zip(x, y))
                diag += p*a
                cross += p*k
                diag2 += p*a*a
                cross2 += p*k*k
                mean += p*k/(1+a)
                variance += p*(b-k*k/(1+a))
        inv = Q(1, walks)
        assert (diag, cross) == (2 + 6*inv, -2)
        assert diag2 - diag**2 == 16*inv + 72*inv**2 - 24*inv**3
        assert cross2 - cross**2 == 8*inv + 20*inv**2
        if walks == 1:
            assert (mean, variance) == (Q(-2, 17), Q(104, 17))


def check_ring():
    eye = np.eye(8)
    lap = eye - (np.roll(eye, 1, axis=1) + np.roll(eye, -1, axis=1)) / 2
    rows = [[(j, Q(row[j])) for j in np.flatnonzero(row)] for row in lap]
    beta = 2 / (1 + exp(-1))
    for b, g, sigma in [(-beta/2, beta**2/8, log1p(exp(1))), (-2.15, .9, 1.5)]:
        root = sigma * (eye + b*lap + g*(lap @ lap))
        kernel = root @ root.T
        bias = 0.
        for probability, _, deposits in paths(rows, 0, 2, Q(1, 2)):
            feature = np.zeros(8)
            for coef, (vertex, load) in zip((1, b, g), deposits):
                if vertex >= 0:
                    feature[vertex] += sigma * coef * float(load)
            bias += float(probability) * np.square(feature - root[0]).sum()
        np.testing.assert_allclose(bias, sigma**2 * (7.5*b*b + 13*b*g + 613*g*g/8),
                                   rtol=1e-13)
        print(f"ring D = {bias:.9f}, D/1024 = {bias/1024:.9f}")
    print("stress ring: W, mean, latent variance, NLL, all-vertex condition number")
    for walks in (np.inf, 100, 1024):
        delta = bias / walks
        train = kernel[0, 0] + .05 + delta
        mean = kernel[1, 0] / train
        var = kernel[1, 1] + delta - kernel[1, 0] * mean
        nll = (log(2*np.pi*train) + 1/train) / 2
        cond = np.linalg.cond(kernel + (.05+delta)*eye)
        print(f"{walks:>4} {mean:.7f} {var:.7f} {nll:.7f} {cond:.7f}")


if __name__ == "__main__":
    # The duplicate destination, stored zero, and empty row exercise slot semantics.
    graph = [[(0, 1), (1, -1), (1, 2)], [(0, -2), (1, 0), (2, 1)], []]
    count = sum(check_prefixes(graph, survival, 2) for survival in (Q(2, 3), Q(1)))
    print(f"{count} exact coordinate moment checks through fourth order passed")
    check_gram_and_gp()
    print("exact Gram means, variances at W=1,2,3 and two-vertex posterior check passed")
    check_ring()

