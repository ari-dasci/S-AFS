"""Bayesian signed-rank test (Benavoli et al., 2017): probabilities that the difference A - B is below, within and above
the region of practical equivalence. As in Eq. (11) of that paper, the posterior mass of each region adds w_i w_j over all
the ordered pairs (i, j) of differences, the pseudo-observation and the diagonal included.
"""
import numpy as np, pandas as pd
def signrank(d, rope, prior=1.0, ns=50000, seed=0):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; x = np.r_[0.0, d]; n = len(x)
    w = np.r_[prior, np.ones(n - 1)]; W = np.random.default_rng(seed).dirichlet(w, ns)
    S = x[:, None] + x[None, :]; U = np.ones((n, n))
    L, R = (S < -2 * rope) * U, (S > 2 * rope) * U; Z = U - L - R
    pl, pr, pz = (np.einsum('si,ij,sj->s', W, C, W) for C in (L, R, Z))
    win = np.argmax(np.c_[pl, pz, pr], 1)
    return (win == 0).mean(), (win == 1).mean(), (win == 2).mean()
