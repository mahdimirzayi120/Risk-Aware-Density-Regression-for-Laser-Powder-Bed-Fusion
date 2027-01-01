"""Select every final configuration on ALL development rows (paper-grouped inner CV) and freeze it."""
import hashlib, importlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from lpbf import CFG, ROOT, TAU
from lpbf.data import load
from lpbf.features import frame
from lpbf.models import CTDWR_GRID, GRID, REP, Learner, clip, design, fit_predict
from lpbf.protocol import guardrail_select, inner, rmse
k4 = importlib.import_module("04_kshot_dev")
d = load("dev"); X, y, G = frame(d), d.rd.to_numpy(), pd.factorize(d.group)[0]
sp = inner("lpo", d); P = {r: [design(r, X.iloc[a], X.iloc[b]) for a, b in sp] for r in set(REP.values())}
lock = {"baselines": {}}


def oof(fn):
    o = np.empty(len(y))
    for i, (a, b) in enumerate(sp):
        o[b] = fn(i, a)
    return o


base0 = None
for m, grid in GRID.items():
    c = [oof(lambda i, a: fit_predict(m, h, P[REP[m]][i][0], y[a], P[REP[m]][i][1])["score"]) for h in grid]
    i = int(np.argmin([log_loss(y >= TAU, o) if m.startswith("Log") else rmse(y, o) for o in c]))
    lock["baselines"][m] = grid[i]
    if m == "KRR-RBF":
        base0 = c[i]
hp = lock["baselines"]["KRR-RBF"]
L = [Learner("KRR-RBF", hp, A, y[a], B) for (a, _), (A, B) in zip(sp, P["log"])]
j = guardrail_select(y, base0, [oof(lambda i, a: L[i].predict(**h)[0]) for h in CTDWR_GRID])
s = guardrail_select(y, base0, [clip(base0 - q) for q in CFG["grid_shift"]])
lock["C-TDWR"] = {} if j is None else CTDWR_GRID[j]
lock["shift"] = 0.0 if s is None else CFG["grid_shift"][s]
h, l, q = k4.select(d, X, y, G)
lock["RI"] = {"hp": h, "loss": l, "shift": q, "loss_prespecified": k4.PRE}
lock["analysis_plan"] = {
    "primary": "FAR at tau=95 without extra threshold, C-TDWR vs unmodified KRR, zero-shot, all test rows; read with TAR and RMSE",
    "secondary": ["C-TDWR vs KRR+shift", "TOE-RMSE", "far_macro (mean over papers), because one paper holds 52 of 80 test defects", "k-shot, k in 0,3,5,10"],
    "uncertainty": "paper-cluster bootstrap, 95% percentile interval", "test_openings_allowed": 1}
f = ROOT / "data/processed.csv"; lock["data_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
json.dump(lock, open(ROOT / "configs/final_lock.json", "w"), indent=1); print(json.dumps(lock, indent=1))
