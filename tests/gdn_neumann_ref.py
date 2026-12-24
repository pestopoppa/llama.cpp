"""One scalar-gated GDN head. Parents precede children, with -1 selecting S0.

Inputs are node-major Q, K, V, log decay and beta, plus a key-by-value S0.
Both evaluators return per-node deltas, state snapshots and scaled attention.
"""

from ctypes import c_float
from math import exp, sqrt


def f32(x):
    return c_float(x).value


def _dot(a, b):
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total = f32(total + f32(x * y))
    return total


def _project(x, state):
    return [_dot(x, col) for col in zip(*state, strict=True)]


def _inputs(parents, q, k, v, g, beta, s0):
    if any(type(p) is not int or not -1 <= p < i for i, p in enumerate(parents)):
        raise ValueError("expected -1 or an earlier parent")
    if any(len(x) != len(parents) for x in (q, k, v, g, beta)):
        raise ValueError("expected one input per node")
    if not len(s0) or not len(s0[0]) or any(
        len(row) != width for matrix, width in ((q, len(s0)), (k, len(s0)),
                                                (v, len(s0[0])), (s0, len(s0[0])))
        for row in matrix
    ):
        raise ValueError("inconsistent head dimensions")
    q, k, v, s0 = ([[f32(x) for x in row] for row in m] for m in (q, k, v, s0))
    return q, k, v, [f32(exp(f32(x))) for x in g], list(map(f32, beta)), s0


def _attention(q, states, width):
    scale = f32(1 / f32(sqrt(width)))
    return [[f32(scale * x) for x in _project(row, state)] for row, state in zip(q, states, strict=True)]


def recurrent(parents, q, k, v, g, beta, s0):
    """AK-DTREE-2 non-KDA equations from gated_delta_net.cu, with serial dot reductions."""
    q, k, v, gamma, beta, s0 = _inputs(parents, q, k, v, g, beta, s0)
    deltas, states = [], []
    for i, p in enumerate(parents):
        prev = s0 if p < 0 else states[p]
        kv = _project(k[i], prev)
        delta = [f32(beta[i] * f32(x - f32(gamma[i] * y))) for x, y in zip(v[i], kv, strict=True)]
        deltas.append(delta)
        states.append([[f32(f32(gamma[i] * x) + f32(k[i][r] * delta[c]))
                        for c, x in enumerate(row)] for r, row in enumerate(prev)])
    return deltas, states, _attention(q, states, len(s0))


def _square(rows):
    # Sparse rows only contain strict ancestors.
    result = []
    for row in rows:
        out = {}
        for j, a in row.items():
            for col, b in rows[j].items():
                out[col] = f32(out.get(col, 0.0) + f32(a * b))
        result.append(out)
    return result


def neumann(parents, q, k, v, g, beta, s0):
    """Solve (I - N) U = beta * (V - D0 K S0) by repeated squaring."""
    q, k, v, gamma, beta, s0 = _inputs(parents, q, k, v, g, beta, s0)
    paths, initial, power, u = [], [], [], []
    for i, p in enumerate(parents):
        # D[i,j] excludes the gate at j. D0 includes the root gate.
        path = {}
        decay = gamma[i]
        while p >= 0:
            path[p] = decay
            decay = f32(decay * gamma[p])
            p = parents[p]
        paths.append(path)
        initial.append(decay)
        power.append({j: f32(-beta[i] * f32(d * _dot(k[i], k[j]))) for j, d in path.items()})
        u.append([f32(beta[i] * f32(x - f32(decay * y)))
                  for x, y in zip(v[i], _project(k[i], s0), strict=True)])

    rounds = max(map(len, paths), default=0).bit_length()
    for step in range(rounds):
        u = [[f32(x + _dot(row.values(), (u[j][c] for j in row))) for c, x in enumerate(u[i])]
             for i, row in enumerate(power)]
        if step + 1 < rounds:
            power = _square(power)

    # Reconstruct each snapshot independently from S0 and the solved updates.
    states = []
    for i, path in enumerate(paths):
        state = [[f32(initial[i] * x) for x in row] for row in s0]
        for j, d in {**path, i: 1.0}.items():
            for r, row in enumerate(state):
                key = f32(d * k[j][r])
                for c, value in enumerate(u[j]):
                    row[c] = f32(row[c] + f32(key * value))
        states.append(state)
    return u, states, _attention(q, states, len(s0))
