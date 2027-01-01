"""Does nominal alloy chemistry add information beyond the alloy label? Linear RSM and kernel learners.
With one fixed nominal composition per alloy, 6 alloys span at most 5 centred directions."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from lpbf import ROOT, TAB
from lpbf.ctdwr import _Dual, _Primal, fit
from lpbf.data import load
from lpbf.features import frame, transformer
from lpbf.metrics import evaluate
from lpbf.models import clip
from lpbf.protocol import inner, outer, rmse

d = load("dev"); X, y = frame(d), d.rd.to_numpy()
C = pd.read_csv(ROOT / "data/alloy_compositions.csv").set_index("alloy").iloc[:, 2:]
D = pd.read_csv(ROOT / "data/alloy_composition_descriptors.csv").set_index("alloy")
Z = {"composition": pd.concat([C, D], axis=1), "descriptors": D}
M = pd.concat([C, D], axis=1); M = (M - M.mean()) / M.std().replace(0, 1)
print("rank of centred composition+descriptor matrix:", np.linalg.matrix_rank(M.to_numpy()), "of", M.shape)


def feats(kind, rep, tr, te):
    X0 = X.copy(); X0["material"] = "x"                 # remove the label, then add one alloy code
    t = transformer(rep).fit(X0.iloc[tr]); A, B = t.transform(X0.iloc[tr]), t.transform(X0.iloc[te])
    if kind == "none":
        return A, B
    mats = d.material.to_numpy()
    if kind.startswith("one-hot"):
        lv = np.unique(mats[tr]); E = (mats[:, None] == lv).astype(float)
    else:
        E = Z[kind.split(" ")[0]].loc[mats].to_numpy(float)
        E = StandardScaler().fit(E[tr]).transform(E)
        if rep == "log":
            E = E * np.sqrt(2 / E.shape[1])             # same average squared distance as one-hot
    A, B = np.hstack([A, E[tr]]), np.hstack([B, E[te]])
    if "process" in kind:
        m = 7                                            # first 7 columns: standardised log process variables
        f = lambda Q, e: np.hstack([Q, (Q[:, :m, None] * e[:, None, :]).reshape(len(Q), -1)])
        A, B = f(A, E[tr]), f(B, E[te])
    return A, B


def one(scheme, seed, tr, te, base, kind):
    rep = "rsm" if base == "Ridge-RSM" else "log"
    A, B = feats(kind, rep, tr, te); sp = inner(scheme, d.iloc[tr].reset_index(drop=True)); ya = y[tr]
    P = [(A[a], ya[a], A[b], b) for a, b in sp]

    def pred(U, v, V, lam):
        if rep == "rsm":
            th, _ = fit(_Primal(U, lam), v, np.ones_like(v)); return clip(V @ th[:-1] + th[-1])
        th, _ = fit(_Dual(rbf_kernel(U, gamma=.05), lam), v, np.ones_like(v)); return clip(rbf_kernel(V, U, gamma=.05) @ th[:-1] + th[-1])
    best = min([.1, 1., 10., 100., 1000., 10000.] if rep == "rsm" else [.03, .1, .3, 1., 3.],
               key=lambda l: rmse(np.concatenate([ya[b] for *_, b in P]), np.concatenate([pred(U, v, V, l) for U, v, V, _ in P])))
    return dict(scheme=scheme, seed=seed, base=base, alloy_code=kind, row=te, f=pred(A, ya, B, best))


KIND = {"Ridge-RSM": ["none", "one-hot", "composition", "one-hot x process", "descriptors x process"],
        "KRR-RBF": ["none", "one-hot", "composition", "descriptors"]}
r = Parallel(-1)(delayed(one)(s, *t, b, k) for s in ("random", "lpo", "loao") for t in outer(s, d) for b in KIND for k in KIND[b])
P = pd.concat([pd.DataFrame(q) for q in r]); out = []
for key, g in P.groupby(["scheme", "base", "alloy_code", "seed"]):
    out.append(dict(zip(["scheme", "base", "alloy_code", "seed"], key)) | evaluate(y[g.row], g.f.to_numpy()))
o = pd.DataFrame(out).groupby(["scheme", "base", "alloy_code"]).mean().drop(columns="seed")
o.to_csv(TAB / "composition.csv"); print(o[["rmse", "toe_rmse", "far", "tar", "auc"]].round(3).to_string())
