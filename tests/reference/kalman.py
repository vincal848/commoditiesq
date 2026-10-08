"""Reference Kalman filter: scalar loops mirroring cpp/src/kalman.cpp line for line.

Linear Gaussian state space, observations processed one at a time
(univariate treatment, diagonal measurement noise):

    x_t = A_t x_{t-1} + c_t + eta_t,   eta_t ~ N(0, Q_t)     (t >= 1)
    y_ti = d_ti + Z_ti . x_t + eps_ti,  eps_ti ~ N(0, h_i)

NaN observations are skipped. Returns (log-likelihood, filtered states).
"""

import math

import numpy as np
import numpy.typing as npt

LOG_2PI = math.log(2.0 * math.pi)
F64 = npt.NDArray[np.float64]


def kalman_filter(
    y: F64, Z: F64, d: F64, A: F64, c: F64, Q: F64, h: F64, x0: F64, P0: F64
) -> tuple[float, F64]:
    T, m = y.shape
    k = x0.shape[0]
    x = [float(v) for v in x0]
    P = [[float(P0[i, j]) for j in range(k)] for i in range(k)]
    filtered = np.empty((T, k))
    ll = 0.0
    for t in range(T):
        if t > 0:
            xn = [0.0] * k
            for i in range(k):
                s = float(c[t, i])
                for j in range(k):
                    s += float(A[t, i, j]) * x[j]
                xn[i] = s
            AP = [[0.0] * k for _ in range(k)]
            for i in range(k):
                for j in range(k):
                    s = 0.0
                    for n in range(k):
                        s += float(A[t, i, n]) * P[n][j]
                    AP[i][j] = s
            Pn = [[0.0] * k for _ in range(k)]
            for i in range(k):
                for j in range(k):
                    s = float(Q[t, i, j])
                    for n in range(k):
                        s += AP[i][n] * float(A[t, j, n])
                    Pn[i][j] = s
            x, P = xn, Pn
        for i in range(m):
            yi = float(y[t, i])
            if math.isnan(yi):
                continue
            s = float(d[t, i])
            for j in range(k):
                s += float(Z[t, i, j]) * x[j]
            v = yi - s
            PZ = [0.0] * k
            for j in range(k):
                acc = 0.0
                for n in range(k):
                    acc += P[j][n] * float(Z[t, i, n])
                PZ[j] = acc
            F = float(h[i])
            for j in range(k):
                F += float(Z[t, i, j]) * PZ[j]
            for j in range(k):
                Kj = PZ[j] / F
                x[j] += Kj * v
                for n in range(k):
                    P[j][n] -= Kj * PZ[n]
            ll += -0.5 * (LOG_2PI + math.log(F) + v * v / F)
        filtered[t] = x
    return ll, filtered
