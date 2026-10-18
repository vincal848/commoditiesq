"""Reference LSMC backward induction: scalar loops mirroring cpp/src/lsmc.cpp line for line.

Inventory on a grid v[0..L-1]. On day t (0..T-1) the holder moves from level i to
j within [i - down[t, i], i + up[t, i]] and within the allowed range [lo[t+1], hi[t+1]],
receiving cash -(v_j - v_i) (trade S buy + cost_in) when injecting and (v_i - v_j)
(trade S - cost_out) when withdrawing, plus pay[j] S for ending the day in
level j (trade = 1, pay = 0 is storage; trade = 0 with pay > 0 is a plant that
earns while running and pays to switch). The continuation value of each level j is
estimated by least squares of df[t] V_{t+1}[:, j] on 1, x, ..., x^degree with
x = S / F0 - 1 (ridge-stabilized normal equations, Cholesky); the decision
maximizes cash + estimate, and the value carried back is cash + df V_{t+1}
on the chosen path (Longstaff-Schwartz). Returns V_0[:, i0] per path.
"""

import math

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]


def lsmc_inventory(
    S: F64,
    F0: F64,
    df: F64,
    v: F64,
    up: I64,
    down: I64,
    lo: I64,
    hi: I64,
    i0: int,
    cost_in: float,
    cost_out: float,
    degree: int,
    ridge: float,
    trade: float = 1.0,
    pay: F64 | None = None,
    buy: float = 1.0,
) -> F64:
    n, T = S.shape
    L = v.shape[0]
    pay_j = [0.0] * L if pay is None else [float(x) for x in pay]
    d1 = degree + 1
    nxt = [[0.0] * L for _ in range(n)]
    for t in range(T - 1, -1, -1):
        B = [[0.0] * d1 for _ in range(n)]
        for p in range(n):
            x = float(S[p, t]) / float(F0[t]) - 1.0
            B[p][0] = 1.0
            for k in range(1, d1):
                B[p][k] = B[p][k - 1] * x
        A = [[0.0] * d1 for _ in range(d1)]
        for a in range(d1):
            for b in range(d1):
                s = 0.0
                for p in range(n):
                    s += B[p][a] * B[p][b]
                A[a][b] = s
            A[a][a] += ridge
        G = [[0.0] * d1 for _ in range(d1)]  # Cholesky: A = G G'
        for a in range(d1):
            for b in range(a + 1):
                s = A[a][b]
                for k in range(b):
                    s -= G[a][k] * G[b][k]
                G[a][b] = math.sqrt(s) if a == b else s / G[b][b]
        chat = [[0.0] * L for _ in range(n)]
        dft = float(df[t])
        for j in range(int(lo[t + 1]), int(hi[t + 1]) + 1):
            rhs = [0.0] * d1
            for a in range(d1):
                s = 0.0
                for p in range(n):
                    s += B[p][a] * (dft * nxt[p][j])
                rhs[a] = s
            y = [0.0] * d1
            for a in range(d1):
                s = rhs[a]
                for k in range(a):
                    s -= G[a][k] * y[k]
                y[a] = s / G[a][a]
            coef = [0.0] * d1
            for a in range(d1 - 1, -1, -1):
                s = y[a]
                for k in range(a + 1, d1):
                    s -= G[k][a] * coef[k]
                coef[a] = s / G[a][a]
            for p in range(n):
                s = 0.0
                for a in range(d1):
                    s += B[p][a] * coef[a]
                chat[p][j] = s
        cur = [[0.0] * L for _ in range(n)]
        for i in range(int(lo[t]), int(hi[t]) + 1):
            jmin = max(int(lo[t + 1]), i - int(down[t, i]))
            jmax = min(int(hi[t + 1]), i + int(up[t, i]))
            for p in range(n):
                price = float(S[p, t])
                best = -math.inf
                best_j = jmin
                best_cash = 0.0
                for j in range(jmin, jmax + 1):
                    dv = float(v[j]) - float(v[i])
                    if dv > 0:
                        cash = -dv * (price * trade * buy + cost_in)
                    elif dv < 0:
                        cash = -dv * (price * trade - cost_out)
                    else:
                        cash = 0.0
                    cash = cash + pay_j[j] * price
                    value = cash + chat[p][j]
                    if value > best:
                        best = value
                        best_j = j
                        best_cash = cash
                cur[p][i] = best_cash + dft * nxt[p][best_j]
        nxt = cur
    return np.array([nxt[p][i0] for p in range(n)])
