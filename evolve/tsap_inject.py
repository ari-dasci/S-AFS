"""Synthetic anomaly generator used by the exploratory scripts state_route*.py and evolve_driver3.py.
"""
import numpy as np


def inject(Z0, rng):
    Z = Z0.copy(); n, C = Z.shape; mask = np.zeros(n, bool); covered = 0; tries = 0
    while covered < 0.10 * n and tries < 100000:
        tries += 1
        L = int(round(np.exp(rng.uniform(np.log(10), np.log(400)))))
        if L >= n // 4: continue
        s = int(rng.integers(1, n - L))
        if mask[max(0, s - 10):s + L + 10].any(): continue
        typ = int(rng.integers(6)); k = max(1, int(round(rng.uniform(0.1, 0.5) * C))); ch = rng.choice(C, k, replace=False)
        sign = rng.choice([-1.0, 1.0], size=k); seg = slice(s, s + L)
        if typ == 0: Z[seg, ch] += sign * rng.uniform(2, 5, size=k)
        elif typ == 1: Z[seg, ch] += np.outer(np.linspace(0, 1, L), sign * rng.uniform(2, 5, size=k))
        elif typ == 2:
            m = Z[seg][:, ch].mean(0); Z[seg, ch] = m + (Z[seg][:, ch] - m) * rng.uniform(3, 6, size=k) + rng.normal(0, 1, (L, k))
        elif typ == 3: Z[seg, ch] = Z[s - 1, ch]
        elif typ == 4:
            idx = s + rng.choice(L, min(int(rng.integers(1, 6)), L), replace=False)
            Z[np.ix_(idx, ch)] += sign * rng.uniform(4, 8, size=(len(idx), k))
            mask[idx] = True; covered += len(idx); continue
        else:
            s2 = int(rng.integers(0, n - L)); Z[seg, ch] = Z0[s2:s2 + L, ch][::-1]
        mask[seg] = True; covered += L
    return Z, mask
