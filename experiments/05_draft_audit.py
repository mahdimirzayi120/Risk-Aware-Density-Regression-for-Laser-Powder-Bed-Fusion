"""Evidence for the corrections made to the unreviewed Phase 2 draft (development rows, random 5-fold, seed 42)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from lpbf import TAB, TAU
from lpbf.ctdwr import _Primal, denseweight, draft_weights, fit, silverman, tail_weights
from lpbf.data import load
from lpbf.features import frame
from lpbf.metrics import evaluate
from lpbf.models import design
from sklearn.neighbors import KernelDensity

d = load("dev"); X, y = frame(d), d.rd.to_numpy()


def inverse_density(y):                      # what the draft called "DenseWeight"
    p = np.exp(KernelDensity(bandwidth=silverman(y)).fit(y[:, None]).score_samples(y[:, None]))
    w = 1 / np.maximum(p, 1e-12); w = np.clip(w, *np.quantile(w, [.01, .99]))
    return w / w.mean()


rows = []
for rep in ("raw", "rsm"):
    for name, wf in {"Ridge (uniform)": np.ones_like, "inverse density (draft 'DenseWeight')": inverse_density,
                     "DenseWeight, alpha=0.5": lambda v: denseweight(v, .5), "DenseWeight, alpha=0.9": lambda v: denseweight(v, .9),
                     "DenseWeight, alpha=1.0": lambda v: denseweight(v, 1.)}.items():
        f = np.empty(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
            A, B = design(rep, X.iloc[tr], X.iloc[te])
            th, _ = fit(_Primal(A, 1.0), y[tr], wf(y[tr])); f[te] = B @ th[:-1] + th[-1]
        rows.append({"features": rep, "weighting": name, **evaluate(y, f)})
pd.DataFrame(rows).to_csv(TAB / "audit_denseweight.csv", index=False)
b = pd.cut(d.rd, [0, 80, 90, 92, 94, 95, 97, 99, 100.01], right=False)
W = pd.DataFrame({"band": b.astype(str), "draft": draft_weights(y), "proposed_wmax2": tail_weights(y, 2.),
                  "denseweight_1": denseweight(y, 1.), "inverse_density": inverse_density(y), "n": 1})
W.groupby("band").agg({"n": "sum", "draft": "mean", "proposed_wmax2": "mean", "denseweight_1": "mean", "inverse_density": "mean"}).to_csv(TAB / "audit_weights.csv")
print(pd.DataFrame(rows)[["features", "weighting", "rmse", "toe_rmse", "far", "tar", "auc"]].round(3).to_string())
print(open(TAB / "audit_weights.csv").read())
