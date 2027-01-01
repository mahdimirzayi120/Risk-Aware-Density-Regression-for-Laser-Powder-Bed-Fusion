"""Opens the held-out test set with the frozen configuration. Fits on dev, predicts test, saves raw predictions."""
import hashlib, importlib, json, sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lpbf import CFG, PRED, ROOT
from lpbf.data import load
from lpbf.features import frame
from lpbf.mixed import fit_predict_ri
from lpbf.models import GRID, REP, Learner, clip, design, fit_predict
k4 = importlib.import_module("04_kshot_dev")
log = ROOT / "results/test_opening_log.txt"
lb = (ROOT / "configs/final_lock.json").read_bytes(); lock = json.loads(lb)
assert hashlib.sha256((ROOT / "data/processed.csv").read_bytes()).hexdigest() == lock["data_sha256"]
if log.exists() and "--reproduce" not in sys.argv:
    sys.exit("Test set already opened; pass --reproduce to recompute the same locked configuration.")
log.open("a").write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC  lock sha256={hashlib.sha256(lb).hexdigest()}\n")
a, b = load("dev"), load("test")
Xa, Xb, y, yb = frame(a), frame(b), a.rd.to_numpy(), b.rd.to_numpy()
cod = {g: i for i, g in enumerate(pd.unique(pd.concat([a.group, b.group])))}
ga, gb, rows = a.group.map(cod).to_numpy(), b.group.map(cod).to_numpy(), np.arange(len(b))
D = {r: design(r, Xa, Xb) for r in set(REP.values())}
out = []
add = lambda v, f, score=None, acc=None: out.append(pd.DataFrame({"row": rows, "variant": v, "f": f,
      "score": f if score is None else score, "accept": (f >= 95) if acc is None else acc}))
for m, hp in lock["baselines"].items():
    o = fit_predict(m, hp, D[REP[m]][0], y, D[REP[m]][1])
    add(m, np.nan if o["f"] is None else o["f"], o["score"], o["accept"])
A, B = D["log"]; L = Learner("KRR-RBF", lock["baselines"]["KRR-RBF"], A, y, B)
f0 = L.predict(1., 0., 1.)[0]
if lock["C-TDWR"]:
    add("C-TDWR", L.predict(**lock["C-TDWR"])[0])
else:
    add("C-TDWR", f0)
add("C-TDWR (alpha=5)", L.predict(5., 0., 2.)[0]); add("KRR+shift", clip(f0 - lock["shift"]))
R = lock["RI"]
plan = {"KRR": ({**lock["baselines"]["KRR-RBF"], "rho": 0.}, {}, 0.), "KRR+RI": (R["hp"], {}, 0.), "KRR+RI+shift": (R["hp"], {}, R["shift"]),
        "C-TDWR+RI": (R["hp"], R["loss"], 0.), "C-TDWR+RI (alpha=5)": (R["hp"], R["loss_prespecified"], 0.)}
for v, (h, l, s) in list(plan.items())[1:]:
    add(v, clip(fit_predict_ri(A, y, ga, B, h, l) - s))
pd.concat(out).to_parquet(PRED / "test_zero.parquet", index=False)
n = CFG["kshot_draws_test"]
r = Parallel(-1)(delayed(k4.run_papers)(A, y, ga, B[gb == p], yb[gb == p], gb[gb == p], rows[gb == p], plan, n, 99)
                 for p in np.unique(gb) if (gb == p).sum() >= CFG["kshot_reserve"] + CFG["kshot_min_eval"])
pd.concat(r).to_parquet(PRED / "test_kshot.parquet", index=False)
print("done")
