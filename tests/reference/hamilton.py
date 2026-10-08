"""Reference Hamilton filter: scalar loops mirroring cpp/src/hamilton.cpp line for line.

Markov chain with transition matrix P[i, j] = P(s_t = j | s_{t-1} = i), initial
probabilities pi0 for s_0, and per-step log densities logeta[t, j] of the
observation given s_t = j. Returns (log-likelihood, filtered P(s_t = j | data to t)).
"""

import math

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


def hamilton_filter(logeta: F64, P: F64, pi0: F64) -> tuple[float, F64]:
    T, K = logeta.shape
    prob = [float(v) for v in pi0]
    filtered = np.empty((T, K))
    ll = 0.0
    for t in range(T):
        pred = [0.0] * K
        if t == 0:
            pred = list(prob)
        else:
            for j in range(K):
                s = 0.0
                for i in range(K):
                    s += prob[i] * float(P[i, j])
                pred[j] = s
        m = float(logeta[t, 0])
        for j in range(1, K):
            if float(logeta[t, j]) > m:
                m = float(logeta[t, j])
        f = 0.0
        for j in range(K):
            pred[j] = pred[j] * math.exp(float(logeta[t, j]) - m)
            f += pred[j]
        for j in range(K):
            prob[j] = pred[j] / f
        ll += m + math.log(f)
        filtered[t] = prob
    return ll, filtered
