"""Paper random intercept inside the kernel, and k-shot calibration to a new laboratory.

f(x, paper) = g(x) + b + u_paper,  g in RKHS(K),  u_paper ~ random intercept.
Penalising g and u jointly equals kernel ridge with  K_tot = K + rho * 1[same paper].
A new paper has u = 0 until k of its own builds are measured and appended to training."""
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from .ctdwr import _Dual, fit, tail_weights
from .models import clip


def fit_predict_ri(A, y, g, B, hp, loss, cal=None, ycal=None):
    """cal: transformed calibration rows of the SAME new paper as B (or None)."""
    K = rbf_kernel(A, gamma=hp["g"]) + hp["rho"] * (g[:, None] == g)
    KB = rbf_kernel(B, A, gamma=hp["g"])
    if cal is not None and len(cal):
        C = rbf_kernel(cal, A, gamma=hp["g"])
        K = np.block([[K, C.T], [C, rbf_kernel(cal, gamma=hp["g"]) + hp["rho"]]])
        KB = np.hstack([KB, rbf_kernel(B, cal, gamma=hp["g"]) + hp["rho"]])
        y = np.r_[y, ycal]
    th, _ = fit(_Dual(K, hp["lam"]), y, tail_weights(y, loss.get("wmax", 1.0)),
                loss.get("alpha", 1.0), loss.get("gamma", 0.0))
    return clip(KB @ th[:-1] + th[-1])


def shrunk_mean(y, g, ycal):
    """Control without process inputs: BLUP of the new paper's mean from its k labels."""
    gm = np.array([y[g == q].mean() for q in np.unique(g)])
    if not len(ycal):
        return gm.mean()
    s2w = np.sum([(np.sum((y[g == q] - y[g == q].mean())**2)) for q in np.unique(g)]) / (len(y) - len(gm))
    s2b = max(gm.var(ddof=1) - s2w / np.median(np.bincount(np.unique(g, return_inverse=True)[1])), 1e-6)
    k = len(ycal)
    return gm.mean() + k * s2b / (k * s2b + s2w) * (ycal.mean() - gm.mean())
