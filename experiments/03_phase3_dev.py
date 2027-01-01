"""Phase 3 on development rows: nested selection of C-TDWR, ablations, shift control, full loss surface.

Per outer fold and base learner:
  1. base hyper-parameters (lambda, kernel width) are tuned by inner RMSE with the UNMODIFIED loss;
  2. inner OOF predictions of all 60 loss settings and all shifts are computed;
  3. each variant picks its setting with the same guardrail rule (protocol.guardrail_select)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lpbf import CFG, PRED, TAB
from lpbf.data import load
from lpbf.features import frame
from lpbf.models import CTDWR_GRID, GRID, REP, Learner, clip, denseweight, design, fit_predict
from lpbf.protocol import guardrail_select, inner, outer, rmse

d = load("dev")
X, y = frame(d), d.rd.to_numpy()
SUB = {  # ablation = restriction of the grid
    "C-TDWR (full)": lambda h: True,
    "weights only": lambda h: h["alpha"] == 1 and h["gamma"] == 0,
    "asymmetry only": lambda h: h["wmax"] == 1 and h["gamma"] == 0,
    "crossing only": lambda h: h["wmax"] == 1 and h["alpha"] == 1,
    "weights+asymmetry": lambda h: h["gamma"] == 0,
}


def one(scheme, k, seed, tr, te):
    Xa, ya = X.iloc[tr], y[tr]
    splits = inner(scheme, d.iloc[tr].reset_index(drop=True))
    out, sel, surf = [], [], []
    for base in ("Ridge-RSM", "KRR-RBF"):
        rep = REP[base]
        parts = [design(rep, Xa.iloc[a], Xa.iloc[b]) for a, b in splits]
        A, B = design(rep, Xa, X.iloc[te])
        oofs = []
        for hp in GRID[base]:
            o = np.empty(len(ya))
            for (a, b), (P, Q) in zip(splits, parts):
                o[b] = fit_predict(base, hp, P, ya[a], Q)["f"]
            oofs.append(o)
        i = int(np.argmin([rmse(ya, o) for o in oofs]))
        hp, base_oof = GRID[base][i], oofs[i]
        L = [Learner(base, hp, P, ya[a], Q) for (a, b), (P, Q) in zip(splits, parts)]
        inn = []
        for h in CTDWR_GRID:
            o = np.empty(len(ya))
            for l, (a, b) in zip(L, splits):
                o[b] = l.predict(**h)[0]
            inn.append(o)
        F = Learner(base, hp, A, ya, B)
        outp, its = zip(*[F.predict(**h) for h in CTDWR_GRID])
        f0 = F.predict(1.0, 0.0, 1.0)[0]
        meta = dict(scheme=scheme, seed=seed, fold=k, base=base)

        def add(variant, f, chosen):
            out.append(pd.DataFrame({**meta, "row": te, "variant": variant, "f": f}))
            sel.append({**meta, "variant": variant, **hp, **chosen})
        add("base", f0, {})
        for v, keep in SUB.items():
            idx = [j for j, h in enumerate(CTDWR_GRID) if keep(h)]
            j = guardrail_select(ya, base_oof, [inn[q] for q in idx])
            j = None if j is None else idx[j]
            add(v, f0 if j is None else outp[j], {} if j is None else {**CTDWR_GRID[j], "iters": its[j]})
        sh = CFG["grid_shift"]
        j = guardrail_select(ya, base_oof, [clip(base_oof - s) for s in sh])
        add("base + shift", clip(f0 - (0 if j is None else sh[j])), {"shift": 0 if j is None else sh[j]})
        surf.append(pd.DataFrame({**{q: v for q, v in meta.items()}, "row": np.tile(te, len(CTDWR_GRID)),
                                  **{q: np.repeat([h[q] for h in CTDWR_GRID], len(te)) for q in ("alpha", "gamma", "wmax")},
                                  "f": np.concatenate(outp), "iters": np.repeat(its, len(te))}))
    return pd.concat(out), sel, pd.concat(surf)


jobs = [(s, k, *t) for s in ("lpo", "random") for k, t in enumerate(outer(s, d))]
res = Parallel(n_jobs=-1, verbose=1)(delayed(one)(*j) for j in jobs)
pd.concat([r[0] for r in res]).to_parquet(PRED / "phase3_oof.parquet", index=False)
pd.DataFrame([h for r in res for h in r[1]]).to_csv(TAB / "phase3_selected_settings.csv", index=False)
pd.concat([r[2] for r in res]).to_parquet(PRED / "phase3_surface.parquet", index=False)
