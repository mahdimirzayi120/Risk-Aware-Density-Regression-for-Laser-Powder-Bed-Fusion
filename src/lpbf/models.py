"""Baselines and the proposed method behind one interface.

fit_predict(name, hp, Xtr, ytr, Xte) -> dict(f=density prediction or None, score=acceptance score)
`GRID[name]` is the tuning grid; every grid is searched on the same inner folds."""
from itertools import product
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neighbors import KNeighborsRegressor
from . import CFG, TAU
from .ctdwr import _Dual, _Primal, denseweight, fit, tail_weights
from .features import transformer

G = CFG
LAM, KL, KG = G["grid_lambda"], G["grid_krr_lambda"], G["grid_krr_gamma"]
GRID = {
    "Mean": [{}],
    "OLS-raw": [{"lam": 1e-6}],
    "Ridge-raw": [{"lam": l} for l in LAM],
    "Ridge-RSM": [{"lam": l} for l in LAM],
    "KNN": [{"k": k} for k in G["grid_knn_k"]],
    "KRR-RBF": [{"lam": l, "g": g} for l, g in product(KL, KG)],
    "ExtraTrees": [{"leaf": m} for m in G["grid_et_leaf"]],
    "Logistic-RSM": [{"C": c} for c in G["grid_logit_C"]],
    "DenseWeight-Ridge": [{"lam": l, "dw": a} for l, a in product(LAM, G["grid_dw_alpha"][1:])],
}
REP = {"Mean": "log", "OLS-raw": "raw", "Ridge-raw": "raw", "Ridge-RSM": "rsm", "KNN": "log",
       "KRR-RBF": "log", "ExtraTrees": "log", "Logistic-RSM": "rsm", "DenseWeight-Ridge": "rsm"}
CTDWR_GRID = [{"alpha": a, "gamma": g, "wmax": w} for a, g, w in
              product(G["grid_alpha"], G["grid_crossing"], G["grid_wmax"])]


def clip(f):
    return np.clip(f, 0, 100)          # relative density is a percentage


def design(rep, Xtr, Xte):
    t = transformer(rep).fit(Xtr)
    return t.transform(Xtr), t.transform(Xte)


def fit_predict(name, hp, A, y, B, seed=0):
    """A, B are already transformed with REP[name]."""
    if name == "Mean":
        f = np.full(len(B), y.mean())
    elif name in ("OLS-raw", "Ridge-raw", "Ridge-RSM", "DenseWeight-Ridge"):
        w = denseweight(y, hp["dw"]) if name == "DenseWeight-Ridge" else np.ones_like(y)
        th, _ = fit(_Primal(A, hp["lam"]), y, w)
        f = B @ th[:-1] + th[-1]
    elif name == "KRR-RBF":
        th, _ = fit(_Dual(rbf_kernel(A, gamma=hp["g"]), hp["lam"]), y, np.ones_like(y))
        f = rbf_kernel(B, A, gamma=hp["g"]) @ th[:-1] + th[-1]
    elif name == "KNN":
        f = KNeighborsRegressor(hp["k"], weights="distance").fit(A, y).predict(B)
    elif name == "ExtraTrees":
        f = ExtraTreesRegressor(300, min_samples_leaf=hp["leaf"], random_state=seed, n_jobs=1).fit(A, y).predict(B)
    elif name == "Logistic-RSM":
        p = LogisticRegression(C=hp["C"], max_iter=5000).fit(A, y >= TAU).predict_proba(B)[:, 1]
        return {"f": None, "score": p, "accept": p >= 0.5}
    else:
        raise ValueError(name)
    f = clip(f)
    return {"f": f, "score": f, "accept": f >= TAU}


class Learner:
    """Linear (RSM) or kernel problem prepared once and refitted for many loss settings."""
    def __init__(self, base, hp, A, y, B):
        self.y = y
        if base == "KRR-RBF":
            self.p = _Dual(rbf_kernel(A, gamma=hp["g"]), hp["lam"])
            self.B = rbf_kernel(B, A, gamma=hp["g"])
        else:
            self.p, self.B = _Primal(A, hp["lam"]), B
        self.w = {}

    def predict(self, alpha, gamma, wmax, mix=0.5, bw=1.0):
        k = (wmax, mix, bw)
        if k not in self.w:
            self.w[k] = tail_weights(self.y, wmax, mix, bw)
        th, hist = fit(self.p, self.y, self.w[k], alpha, gamma)
        return clip(self.B @ th[:-1] + th[-1]), len(hist) - 1
