"""Paper-cluster bootstrap. All headline metrics are ratios of per-paper sums, so a resample is a weighted sum."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from . import CFG, TAU


def sums(y, papers, f, accept=None):
    a = (f >= TAU if accept is None else accept).astype(float); D = y < TAU; e2 = (f - y) ** 2
    return pd.DataFrame({"p": papers, "n": 1., "nD": D * 1., "nH": ~D * 1., "fa": a * D, "ta": a * ~D, "se": e2,
                         "to": np.where(D & (f > y), e2, 0.)}).groupby("p").sum()


def ratios(S, w=None):
    """S: papers x columns; w: reps x papers weights."""
    T = (np.ones((1, len(S))) if w is None else w) @ S.to_numpy()
    c = {k: T[:, i] for i, k in enumerate(S.columns)}
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"far": c["fa"] / c["nD"], "tar": c["ta"] / c["nH"], "rmse": np.sqrt(c["se"] / c["n"]),
                             "toe_rmse": np.sqrt(c["to"] / c["nD"])})


def compare(y, papers, F, ref):
    """F: {name: prediction array, or list of arrays averaged over seeds}. CI for each and for the paired difference to ref."""
    S = {k: sum(sums(y, papers, q) for q in (v if isinstance(v, list) else [v])) / (len(v) if isinstance(v, list) else 1)
         for k, v in F.items()}
    P = len(S[ref]); rng = np.random.default_rng(CFG["bootstrap_seed"])
    w = rng.multinomial(P, np.ones(P) / P, CFG["bootstrap_reps"]).astype(float)
    R0, B0, out = ratios(S[ref]), ratios(S[ref], w), []
    for k, s in S.items():
        r, b = ratios(s), ratios(s, w)
        for m in r:
            lo, hi = np.nanpercentile(b[m], [2.5, 97.5]); dl, dh = np.nanpercentile(b[m] - B0[m], [2.5, 97.5])
            row = dict(variant=k, metric=m, value=r[m][0], lo=lo, hi=hi, diff=r[m][0] - R0[m][0], diff_lo=dl, diff_hi=dh)
            if m == "toe_rmse" and k != ref:           # Wilcoxon over papers that contain defects
                q = s.nD > 0; x = np.sqrt(s.to[q] / s.nD[q]) - np.sqrt(S[ref].to[q] / s.nD[q])
                row["wilcoxon_p"] = wilcoxon(x).pvalue if (x != 0).sum() > 5 else np.nan
            out.append(row)
    return pd.DataFrame(out)
