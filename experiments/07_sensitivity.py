"""Sensitivity of C-TDWR (KRR base, alpha=5, wmax=2, gamma=0) to KDE bandwidth and rarity/severity mix, dev rows."""
import pandas as pd
from joblib import Parallel, delayed
from lpbf import TAB
from lpbf.data import load
from lpbf.features import frame
from lpbf.metrics import evaluate
from lpbf.models import Learner, design
from lpbf.protocol import outer
d = load("dev"); X, y = frame(d), d.rd.to_numpy()
S = pd.read_csv(TAB / "phase3_selected_settings.csv").query("base=='KRR-RBF' and variant=='base'").set_index(["scheme", "fold"])
GR = [(m, 1.0) for m in (0., .25, .5, .75, 1.)] + [(.5, b) for b in (.5, 2.)]


def one(s, k, seed, tr, te):
    A, B = design("log", X.iloc[tr], X.iloc[te]); h = S.loc[(s, k)]
    L = Learner("KRR-RBF", dict(lam=h.lam, g=h.g), A, y[tr], B)
    return pd.concat([pd.DataFrame(dict(scheme=s, seed=seed, mix=m, bw_scale=b, row=te, f=L.predict(5., 0., 2., m, b)[0])) for m, b in GR])


r = pd.concat(Parallel(-1)(delayed(one)(s, k, *t) for s in ("random", "lpo") for k, t in enumerate(outer(s, d))))
o = pd.DataFrame([dict(zip(["scheme", "mix", "bw_scale", "seed"], q)) | evaluate(y[g.row], g.f.to_numpy())
                  for q, g in r.groupby(["scheme", "mix", "bw_scale", "seed"])]).groupby(["scheme", "mix", "bw_scale"]).mean().drop(columns="seed")
o.to_csv(TAB / "sensitivity.csv"); print(o[["rmse", "toe_rmse", "far", "tar", "far_at_tar85"]].round(3))
