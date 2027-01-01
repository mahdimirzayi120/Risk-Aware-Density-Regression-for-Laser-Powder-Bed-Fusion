"""Outer/inner splits and selection rules shared by every method."""
import numpy as np
from sklearn.model_selection import GroupKFold, KFold
from . import CFG, TAU


def setting_id(d):
    return d.groupby(["material", "P", "v", "hatch", "layer", "spot", "d50"]).ngroup()


def outer(scheme, d):
    """yields (seed, train_idx, test_idx)"""
    if scheme == "lpo":
        for s in CFG["lpo_seeds"]:
            for tr, te in GroupKFold(CFG["lpo_folds"], shuffle=True, random_state=s).split(d, groups=d.group):
                yield s, tr, te
    elif scheme == "random":
        for s in CFG["random_seeds"]:
            for tr, te in KFold(CFG["random_folds"], shuffle=True, random_state=s).split(d):
                yield s, tr, te
    elif scheme == "setting":                     # replicates of one setting stay together
        g = setting_id(d)
        for s in CFG["random_seeds"]:
            for tr, te in GroupKFold(CFG["random_folds"], shuffle=True, random_state=s).split(d, groups=g):
                yield s, tr, te
    elif scheme == "loao":
        for m in sorted(d.material.unique()):
            yield 0, np.where(d.material != m)[0], np.where(d.material == m)[0]


def inner(scheme, d):
    k, s = CFG["inner_folds"], CFG["inner_seed"]
    if scheme == "random":
        return list(KFold(k, shuffle=True, random_state=s).split(d))
    g = setting_id(d) if scheme == "setting" else d.group      # inner mirrors the outer scheme
    return list(GroupKFold(k, shuffle=True, random_state=s).split(d, groups=g))


def rmse(y, f):
    return float(np.sqrt(np.mean((f - y) ** 2)))


def far_tar(y, f):
    a, D = f >= TAU, y < TAU
    return a[D].mean(), a[~D].mean()


def guardrail_select(y, base, cands):
    """Index of the candidate with the smallest inner-CV FAR subject to
    RMSE <= ratio * RMSE(base) and TAR >= TAR(base) - drop; ties -> smaller TOE-RMSE.
    `base` (the unmodified model) is always feasible, so the rule can decline to act: returns None."""
    lim_r = CFG["guardrail_rmse_ratio"] * rmse(y, base)
    far0, tar0 = far_tar(y, base)
    D = y < TAU
    toe = lambda f: np.sqrt(np.mean(np.maximum(0, f[D] - y[D]) ** 2))
    best, key = None, (far0, toe(base))
    for i, f in enumerate(cands):
        far, tar = far_tar(y, f)
        if rmse(y, f) <= lim_r and tar >= tar0 - CFG["guardrail_tar_drop"]:
            k = (far, toe(f))
            if k < key:
                best, key = i, k
    return best
