"""Phase 2: every baseline, four validation schemes, nested tuning by inner RMSE (log-loss for the
classifier). Development rows only. Writes OOF predictions and chosen hyper-parameters."""
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss
from lpbf import PRED, TAB, TAU
from lpbf.data import load
from lpbf.features import frame
from lpbf.models import GRID, REP, design, fit_predict
from lpbf.protocol import inner, outer, rmse

d = load("dev")
X, y = frame(d), d.rd.to_numpy()


def one(scheme, k, seed, tr, te):
    Xa, ya = X.iloc[tr], y[tr]
    splits = inner(scheme, d.iloc[tr].reset_index(drop=True))
    cache = {r: [design(r, Xa.iloc[a], Xa.iloc[b]) for a, b in splits] for r in set(REP.values())}
    full = {r: design(r, Xa, X.iloc[te]) for r in set(REP.values())}
    preds, hps = [], []
    for name, grid in GRID.items():
        best, bs = grid[0], np.inf
        if len(grid) > 1:
            for hp in grid:
                oof = np.empty(len(ya))
                for (a, b), (A, B) in zip(splits, cache[REP[name]]):
                    oof[b] = fit_predict(name, hp, A, ya[a], B)["score"]
                s = log_loss(ya >= TAU, oof) if name.startswith("Logistic") else rmse(ya, oof)
                if s < bs:
                    best, bs = hp, s
        A, B = full[REP[name]]
        o = fit_predict(name, best, A, ya, B)
        preds.append(pd.DataFrame({"scheme": scheme, "seed": seed, "fold": k, "row": te, "model": name,
                                   "f": np.nan if o["f"] is None else o["f"],
                                   "score": o["score"], "accept": o["accept"]}))
        hps.append({"scheme": scheme, "seed": seed, "fold": k, "model": name, **best})
    return pd.concat(preds), hps


jobs = [(s, k, *t) for s in ("random", "setting", "lpo", "loao") for k, t in enumerate(outer(s, d))]
res = Parallel(n_jobs=-1, verbose=1)(delayed(one)(*j) for j in jobs)
pd.concat([r[0] for r in res]).to_parquet(PRED / "phase2_oof.parquet", index=False)
pd.DataFrame([h for r in res for h in r[1]]).to_csv(TAB / "phase2_hyperparameters.csv", index=False)
