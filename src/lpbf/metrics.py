"""Metric definitions (all RMSE-type values are in percentage points of relative density)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from . import TAU, TAU_C


def _rms(a):
    return float(np.sqrt(np.mean(np.square(a)))) if len(a) else np.nan


def regression_metrics(y, f):
    D = y < TAU
    r = f - y
    return {"rmse": _rms(r), "mae": float(np.mean(np.abs(r))),
            "r2": float(1 - np.sum(r**2) / np.sum((y - y.mean())**2)),
            "tail_rmse": _rms(r[D]), "toe_rmse": _rms(np.maximum(0, r[D])),
            "overest_rate": float(np.mean(r[D] > 0)),
            "overest_but_rejected": float(np.mean((r[D] > 0) & (f[D] < TAU)))}


def decision_metrics(y, accept, papers=None):
    D, C = y < TAU, y < TAU_C
    out = {"far": float(np.mean(accept[D])), "tar": float(np.mean(accept[~D])),
           "far_crit": float(np.mean(accept[C])) if C.any() else np.nan}
    out["bacc"] = 0.5 * (1 - out["far"] + out["tar"])
    if papers is not None:
        out["far_macro"] = float(pd.Series(accept[D].astype(float)).groupby(papers[D]).mean().mean())
    return out


def far_at_tar(y, score, target):
    """Smallest FAR over thresholds whose TAR is at least `target` (evaluation curve)."""
    H = np.sort(score[y >= TAU])
    t = H[int(np.floor((1 - target) * len(H) + 1e-9))]
    return float(np.mean(score[y < TAU] >= t))


def ranking_metrics(y, score):
    return {"auc": float(roc_auc_score(y >= TAU, score)),
            **{f"far_at_tar{int(t*100)}": far_at_tar(y, score, t) for t in (.80, .85, .90)}}


def evaluate(y, f, papers=None, score=None, accept=None):
    """f: density prediction (None for pure classifiers); score/accept default to f and f>=tau."""
    score = f if score is None else score
    accept = (f >= TAU) if accept is None else accept
    out = {} if f is None else regression_metrics(y, f)
    return {**out, **decision_metrics(y, accept, papers), **ranking_metrics(y, score)}
