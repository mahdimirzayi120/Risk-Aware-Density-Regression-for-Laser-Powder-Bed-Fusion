"""Turns raw predictions into every table quoted in the reports."""
import numpy as np
import pandas as pd
from lpbf import PRED, TAB, TAU
from lpbf.data import load
from lpbf.metrics import evaluate
from lpbf.stats import compare
d, t = load("dev"), load("test"); y, pp = d.rd.to_numpy(), d.paper.to_numpy()


def summ(df, by, y, pp):
    R = []
    for k, g in df.groupby(by + ["seed"]):
        r = g.row.to_numpy(); f = None if g.f.isna().all() else g.f.to_numpy()
        ex = dict(score=g.score.to_numpy(), accept=g.accept.to_numpy()) if "score" in g else {}
        R.append(dict(zip(by + ["seed"], k)) | evaluate(y[r], f, pp[r], **ex))
    g = pd.DataFrame(R).groupby(by)
    return g.mean().drop(columns="seed"), g.std().drop(columns="seed")


def mats(df, key):
    out = {}
    for (v, s), g in df.groupby([key, "seed"]):
        a = np.full(len(y), np.nan); a[g.row] = g.f; out.setdefault(v, []).append(a)
    return out


p2 = pd.read_parquet(PRED / "phase2_oof.parquet"); m, s = summ(p2, ["scheme", "model"], y, pp)
m.to_csv(TAB / "phase2_summary.csv"); s.to_csv(TAB / "phase2_summary_sd.csv")
pd.concat([compare(y, pp, {k: v for k, v in mats(g, "model").items() if not np.isnan(v[0]).any()}, "Ridge-RSM").assign(scheme=c)
           for c, g in p2.groupby("scheme")]).to_csv(TAB / "phase2_bootstrap.csv", index=False)
# over-estimation vs false acceptance, error by density band, by alloy (random-CV, first seed / LPO all seeds)
band = pd.cut(d.rd, [0, 90, 95, 99, 100.01], right=False, labels=["<90", "90-95", "95-99", ">=99"])
E = p2.dropna(subset="f").assign(band=lambda q: band.to_numpy()[q.row], y=lambda q: y[q.row], alloy=lambda q: d.material.to_numpy()[q.row])
E["err"], E["acc"] = E.f - E.y, E.f >= TAU
E.groupby(["scheme", "model", "band"], observed=True).agg(bias=("err", "mean"), rmse=("err", lambda e: np.sqrt((e**2).mean())), accept=("acc", "mean"), n=("row", "nunique")).to_csv(TAB / "phase2_error_by_band.csv")
E[E.y < TAU].groupby(["scheme", "model", "alloy"]).agg(far=("acc", "mean"), n_defect=("row", "nunique")).to_csv(TAB / "phase2_far_by_alloy.csv")
p3 = pd.read_parquet(PRED / "phase3_oof.parquet"); m, s = summ(p3, ["scheme", "base", "variant"], y, pp)
m.to_csv(TAB / "phase3_dev_summary.csv"); s.to_csv(TAB / "phase3_dev_summary_sd.csv")
pd.concat([compare(y, pp, mats(g, "variant"), ref).assign(scheme=c, base=b, ref=ref) for (c, b), g in p3.groupby(["scheme", "base"])
           for ref in ("base", "base + shift")]).to_csv(TAB / "phase3_dev_bootstrap.csv", index=False)
S = pd.read_parquet(PRED / "phase3_surface.parquet"); R = []
for k, g in S.groupby(["scheme", "base", "alpha", "gamma", "wmax", "seed"]):
    R.append(dict(zip(["scheme", "base", "alpha", "gamma", "wmax", "seed"], k)) | evaluate(y[g.row], g.f.to_numpy()) | {"iters": g.iters.mean(), "iters_max": g.iters.max()})
pd.DataFrame(R).groupby(["scheme", "base", "alpha", "gamma", "wmax"]).mean().drop(columns="seed").to_csv(TAB / "phase3_loss_surface.csv")
z = pd.read_parquet(PRED / "ri_zero_oof.parquet"); summ(z, ["variant"], y, pp)[0].to_csv(TAB / "ri_zero_summary.csv")
compare(y, pp, mats(z, "variant"), "KRR").to_csv(TAB / "ri_zero_bootstrap.csv", index=False)


def kshot(df, y, pp):
    df = df.copy(); df["seed"] = df.get("seed", 0) * 1000 + df.draw
    m, s = summ(df, ["k", "variant"], y, pp); return m, s


m, s = kshot(pd.read_parquet(PRED / "kshot_oof.parquet"), y, pp); m.to_csv(TAB / "kshot_dev_summary.csv"); s.to_csv(TAB / "kshot_dev_sd.csv")
if (PRED / "test_zero.parquet").exists():
    yt, pt = t.rd.to_numpy(), t.paper.to_numpy(); z = pd.read_parquet(PRED / "test_zero.parquet").assign(seed=0)
    summ(z, ["variant"], yt, pt)[0].to_csv(TAB / "test_summary.csv")
    F = {v: g.sort_values("row").f.to_numpy() for v, g in z.groupby("variant") if g.f.notna().all()}
    pd.concat([compare(yt, pt, F, r).assign(ref=r) for r in ("KRR-RBF", "KRR+shift")]).to_csv(TAB / "test_bootstrap.csv", index=False)
    big = pt == "10.1155/2020/8404052"
    pd.DataFrame([dict(variant=v, subset=n, **{k: q for k, q in evaluate(yt[i], f[i], pt[i]).items()}) for v, f in F.items()
                  for n, i in (("largest paper only", big), ("without largest paper", ~big))]).to_csv(TAB / "test_without_largest_paper.csv", index=False)
    m, s = kshot(pd.read_parquet(PRED / "test_kshot.parquet"), yt, pt); m.to_csv(TAB / "kshot_test_summary.csv"); s.to_csv(TAB / "kshot_test_sd.csv")
print("tables written")
