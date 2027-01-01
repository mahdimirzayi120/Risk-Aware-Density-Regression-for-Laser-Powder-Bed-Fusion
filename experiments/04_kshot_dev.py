"""Random-intercept C-TDWR and k-shot calibration, leave-paper-out, development rows only.
Every paper with >= reserve+min_eval rows is scored on the SAME rows for every k: `reserve` rows are
drawn first, the first k of them are used for calibration, the rest of the reserve is never scored."""
from itertools import product
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lpbf import CFG, PRED, TAB
from lpbf.data import load
from lpbf.features import frame
from lpbf.mixed import fit_predict_ri, shrunk_mean
from lpbf.models import CTDWR_GRID, clip, design
from lpbf.protocol import guardrail_select, inner, outer, rmse

d = load("dev")
X, y, G = frame(d), d.rd.to_numpy(), pd.factorize(d.group)[0]
HP = [dict(lam=l, g=g, rho=r) for l, g, r in product(CFG["grid_krr_lambda"], CFG["grid_krr_gamma"], CFG["grid_rho"])]
LOSS = [h for h in CTDWR_GRID if h["alpha"] <= 10 and h["gamma"] in (0.0, 5.0)]
PRE = dict(alpha=CFG["prespecified_alpha"], gamma=0.0, wmax=CFG["prespecified_wmax"])


def select(dtr, Xa, ya, ga, rho_grid=True):
    splits = inner("lpo", dtr)
    parts = [design("log", Xa.iloc[a], Xa.iloc[b]) for a, b in splits]

    def oof(hp, loss):
        o = np.empty(len(ya))
        for (a, b), (P, Q) in zip(splits, parts):
            o[b] = fit_predict_ri(P, ya[a], ga[a], Q, hp, loss)
        return o
    grid = [h for h in HP if rho_grid or h["rho"] == 0]
    cand = [oof(h, {}) for h in grid]
    i = int(np.argmin([rmse(ya, o) for o in cand]))
    hp, o0 = grid[i], cand[i]
    j = guardrail_select(ya, o0, [oof(hp, l) for l in LOSS])
    s = guardrail_select(ya, o0, [clip(o0 - q) for q in CFG["grid_shift"]])
    return hp, ({} if j is None else LOSS[j]), (0.0 if s is None else CFG["grid_shift"][s])


def run_papers(A, ya, ga, B, yb, gb, rows, plan, draws, seed):
    """plan: {variant: (hp, loss, shift)}; returns long frame for all k."""
    res, kr, me = [], CFG["kshot_reserve"], CFG["kshot_min_eval"]
    for p in np.unique(gb):
        q = np.where(gb == p)[0]
        if len(q) < kr + me:
            continue
        for r in range(draws):
            perm = np.random.default_rng([seed, int(p), r]).permutation(q)
            res_rows, ev = perm[:kr], np.sort(perm[kr:])
            for k in CFG["kshot"]:
                c, cache = res_rows[:k], {}
                for v, (hp, loss, sh) in plan.items():
                    key = str((hp, loss))
                    if key not in cache:
                        cache[key] = fit_predict_ri(A, ya, ga, B[ev], hp, loss, B[c], yb[c])
                    res.append(pd.DataFrame({"row": rows[ev], "draw": r, "k": k, "variant": v, "f": clip(cache[key] - sh)}))
                res.append(pd.DataFrame({"row": rows[ev], "draw": r, "k": k, "variant": "paper mean only",
                                         "f": shrunk_mean(ya, ga, yb[c])}))
    return pd.concat(res)


def one(seed, k, tr, te):
    dtr = d.iloc[tr].reset_index(drop=True)
    A, B = design("log", X.iloc[tr], X.iloc[te])
    hp0, _, _ = select(dtr, X.iloc[tr], y[tr], G[tr], rho_grid=False)
    hp, loss, sh = select(dtr, X.iloc[tr], y[tr], G[tr])
    plan = {"KRR": (hp0, {}, 0.0), "KRR+RI": (hp, {}, 0.0), "KRR+RI+shift": (hp, {}, sh),
            "C-TDWR+RI": (hp, loss, 0.0), "C-TDWR+RI (alpha=5)": (hp, PRE, 0.0)}
    zero = pd.concat([pd.DataFrame({"row": te, "variant": v, "f": clip(fit_predict_ri(A, y[tr], G[tr], B, h, l) - s)})
                      for v, (h, l, s) in plan.items()]).assign(seed=seed, fold=k)
    ks = run_papers(A, y[tr], G[tr], B, y[te], G[te], te, plan, CFG["kshot_draws_dev"], seed).assign(seed=seed, fold=k)
    return zero, ks, dict(seed=seed, fold=k, **{f"hp_{a}": b for a, b in hp.items()}, **loss, shift=sh)


if __name__ == "__main__":
    res = Parallel(n_jobs=-1, verbose=1)(delayed(one)(s, k, tr, te) for k, (s, tr, te) in enumerate(outer("lpo", d)))
    pd.concat([r[0] for r in res]).to_parquet(PRED / "ri_zero_oof.parquet", index=False)
    pd.concat([r[1] for r in res]).to_parquet(PRED / "kshot_oof.parquet", index=False)
    pd.DataFrame([r[2] for r in res]).to_csv(TAB / "kshot_selected_settings.csv", index=False)
