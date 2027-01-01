"""Markdown tables filled from results/tables (used by the Persian and English Phase 2 reports)."""
import json, pandas as pd
from lpbf import TAB
R = lambda n, **k: pd.read_csv(TAB / f"{n}.csv", **k)
f2 = lambda v: "—" if pd.isna(v) else f"{round(v, 2) + 0.0:.2f}"
f3 = lambda v: "—" if pd.isna(v) else f"{v:.3f}"


def md(h, rows):
    ln = [max(len(str(r[j])) for r in [h] + rows) for j in range(len(h))]; tot = sum(min(l, 60) for l in ln)
    text = [max(len(str(r[j])) for r in rows) > 14 for j in range(len(h))]
    sep = [":" + "-" * max(3, round(min(l, 60) / tot * 90)) + ("-" if t else ":") for l, t in zip(ln, text)]
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in [h, sep] + rows])


def baselines(scheme, h):
    m, s = R("phase2_summary", index_col=[0, 1]).loc[scheme], R("phase2_summary_sd", index_col=[0, 1]).loc[scheme]
    o = ["Mean", "OLS-raw", "Ridge-raw", "Ridge-RSM", "DenseWeight-Ridge", "Logistic-RSM", "KNN", "ExtraTrees", "KRR-RBF"]
    return md(h, [[k, "—" if pd.isna(m.rmse[k]) else f"{m.rmse[k]:.2f} ± {s.rmse[k]:.2f}", f2(m.r2[k]), f2(m.tail_rmse[k]), f2(m.toe_rmse[k]),
                   f"{m.far[k]:.3f} ± {s.far[k]:.3f}", f3(m.tar[k]), f3(m.bacc[k]), f3(m.auc[k])] for k in o])


def composition(h):
    c = R("composition", index_col=[0, 1, 2]); L = [("Ridge-RSM", k) for k in ("none", "one-hot", "composition", "one-hot x process", "descriptors x process")] + [("KRR-RBF", k) for k in ("none", "one-hot", "composition", "descriptors")]
    return md(h, [[b, k.replace(" x ", " × ")] + [f3(c.loc[(s, b, k), q]) if q == "far" else f2(c.loc[(s, b, k), q]) for s in ("random", "lpo", "loao") for q in ("rmse", "far")] for b, k in L])


def audit(h):
    a = R("audit_denseweight"); a = a[a.features == "raw"]
    return md(h, [[r.weighting.replace("inverse density (draft 'DenseWeight')", "inverse density (draft)"), f2(r.rmse), f2(r.toe_rmse), f3(r.far), f3(r.tar), f3(r.auc)] for r in a.itertuples()])


def pilot(h):
    m = R("phase3_loss_surface", index_col=[0, 1, 2, 3, 4]); rows = []
    for a in (1.0, 2.0, 5.0, 10.0, 20.0):
        rows.append([f"{a:g}"] + [g(m.loc[(s, "KRR-RBF", a, 0.0, 2.0), q]) for s in ("random", "lpo") for q, g in (("rmse", f2), ("toe_rmse", f2), ("far", f3), ("tar", f3))])
    return md(h, rows)
