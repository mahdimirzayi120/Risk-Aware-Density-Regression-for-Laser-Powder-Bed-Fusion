"""Dataset figures (Phase 2). Descriptive only: all 1,543 clean rows; no model is fitted to test rows."""
import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity
from lpbf import TAB, TAU, TAU_C
from lpbf.ctdwr import denseweight, draft_weights, silverman, tail_weights
from lpbf.data import load
from lpbf.plotting import *
d = load(); y = d.rd.to_numpy(); AL = sorted(d.material.unique()); facts = {}

# 1 target distribution and share of squared loss
fig, ax = plt.subplots(1, 2, figsize=(7, 2.7), width_ratios=[1.7, 1])
b = np.arange(66, 101, 1.); ax[0].hist(np.clip(y[y < TAU], 66, None), b, color=C[1], ec="w", lw=.8, label=f"RD < 95: {np.sum(y<TAU)} rows ({np.mean(y<TAU):.0%})")
ax[0].hist(y[y >= TAU], b, color=C[0], ec="w", lw=.8, label=f"RD ≥ 95: {np.sum(y>=TAU)} rows ({np.mean(y>=TAU):.0%})")
ax[0].axvline(TAU, color=INK, lw=1); ax[0].axvline(TAU_C, color=INK2, lw=1, ls="--"); ax[0].text(94.7, 330, "τ = 95", ha="right"); ax[0].text(89.7, 330, "τc = 90", ha="right", color=INK2)
ax[0].set(xlabel="Relative density, % (first bin: ≤ 67)", ylabel="Rows", title="Reported density is concentrated near 100%"); ax[0].legend(loc="upper left")
bands = [(0, 80), (80, 90), (90, 95), (95, 97), (97, 99), (99, 101)]
n = [np.mean((y >= l) & (y < h)) for l, h in bands]; ax[1].barh(range(6), n, color=[C[1]] * 3 + [C[0]] * 3, height=.65)
for i, v in enumerate(n): ax[1].text(v + .005, i, f"{v:.1%}", va="center")
ax[1].set_yticks(range(6), ["< 80", "80–90", "90–95", "95–97", "97–99", "≥ 99"]); ax[1].set(title="Share of rows by density band", xlim=(0, .46), xticks=[]); ax[1].grid(False)
save(fig, "eda_target"); facts["skew"] = float(pd.Series(y).skew()); facts["median"] = float(np.median(y)); facts["mean"] = float(y.mean())

# 2 publication structure
g = d.groupby("paper").agg(n=("rd", "size"), t=("defect", "sum"), med=("rd", "median")).sort_values("t", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(7, 2.7))
ax[0].bar(range(len(g)), g.t, color=C[1], width=.8); z = int((g.t == 0).sum()); k = len(g) - z
ax[0].annotate(f"{z} of {len(g)} papers report\nno build below 95%", (k + z / 2, 1), (k + z / 2, 22), ha="center", arrowprops=dict(arrowstyle="-", color=INK2))
ax[0].set(xlabel="Papers, ordered by number of defective rows", ylabel="Rows with RD < 95", title="Defect evidence comes from few papers"); 
cum = np.r_[0, g.t.cumsum() / g.t.sum()]; ax[1].plot(np.arange(len(cum)), cum, color=C[1]); ax[1].plot([5], [cum[5]], "o", color=C[1], ms=6)
ax[1].text(7, cum[5] - .05, f"5 papers hold {cum[5]:.0%}"); ax[1].set(xlabel="Number of papers", ylabel="Cumulative share of defective rows", ylim=(0, 1.02), title="Concentration of the tail")
save(fig, "eda_publication"); facts.update(papers=len(g), papers_without_defect=z, top5_share=float(cum[5]), top10_share=float(cum[10]))

# 3 between-paper spread
q = d.groupby("paper").rd.agg(["median", "min", "max", "size"]).query("size>=5").sort_values("median").reset_index()
al = d.groupby("paper").material.first()
fig, ax = plt.subplots(figsize=(7, 2.6)); ax.vlines(q.index, q["min"], q["max"], color=BASE, lw=1.5); ax.plot(q.index, q["median"], "o", color=C[0], ms=4, label="paper median (line: min–max)")
ax.axhline(TAU, color=INK, lw=1); ax.set(xlabel=f"{len(q)} papers with at least 5 rows, ordered by median", ylabel="Relative density, %", ylim=(60, 101), title="Laboratories differ in level, not only in process settings", xticks=[]); ax.legend(loc="lower right"); save(fig, "eda_papers")
gm = d.groupby("paper").rd.transform("mean"); facts["between_paper_variance_share"] = float(((gm - y.mean())**2).sum() / ((y - y.mean())**2).sum())
am = d.groupby("material").rd.transform("mean"); facts["between_alloy_variance_share"] = float(((am - y.mean())**2).sum() / ((y - y.mean())**2).sum())

# 4 VED windows by alloy
fig, ax = plt.subplots(2, 3, figsize=(7, 4), sharex=True, sharey=True)
for a, m in zip(ax.flat, AL):
    s = d[d.material == m]; D = s.defect == 1
    a.scatter(s.ved[~D], s.rd[~D], s=8, color=C[0], alpha=.55, lw=0, label="RD ≥ 95"); a.scatter(s.ved[D], s.rd[D], s=8, color=C[1], alpha=.65, lw=0, label="RD < 95")
    qs = pd.qcut(s.ved, 7, duplicates="drop"); t = s.groupby(qs, observed=True).agg(x=("ved", "median"), r=("rd", "median")); a.plot(t.x, t.r, color=INK, lw=1.4, label="median in VED bins")
    a.set_xscale("log"); a.set_title(f"{m} (n={len(s)}, {D.mean():.0%} def.)", fontsize=7.5); a.set_ylim(60, 101)
ax[0, 0].legend(loc="lower right", fontsize=6.5); fig.supxlabel("Volumetric energy density, J/mm³ (log scale)", fontsize=8, color=INK2); fig.supylabel("Relative density, %", fontsize=8, color=INK2); save(fig, "eda_ved")
facts["spearman_ved_rd"] = float(d[["ved", "rd"]].corr("spearman").iloc[0, 1])

# 5 same VED, different outcome
o = d[(d.ved > 55) & (d.ved < 75)]; facts["ved55_75"] = dict(n=len(o), lo=float(o.rd.min()), hi=float(o.rd.max()), defect=float(o.defect.mean()))
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
for i, (D, l) in enumerate(((0, "RD ≥ 95"), (1, "RD < 95"))):
    s = d[d.defect == D]; ax[0].scatter(s.v, s.P, s=9, color=C[i], alpha=.5, lw=0, label=l)
ax[0].set(xscale="log", xlabel="Scan speed, mm/s (log)", ylabel="Laser power, W", title="Process map: defects overlap sound builds"); ax[0].legend(loc="upper left")
v = np.array([5, 40, 55, 75, 100, 150, 300, 1500]); r = d.groupby(pd.cut(d.ved, v)).defect.agg(["mean", "size"]); ax[1].bar(range(len(r)), r["mean"], color=C[1], width=.7)
for i, (p, k) in enumerate(r.to_numpy()): ax[1].text(i, p + .008, f"{p:.0%}\nn={int(k)}", ha="center", fontsize=7)
ax[1].set_xticks(range(len(r)), [f"{a}–{b}" for a, b in zip(v, v[1:])], fontsize=6.5, rotation=30); ax[1].set(xlabel="VED, J/mm³", ylabel="Share with RD < 95", ylim=(0, .6), title="Defect rate is U-shaped in energy density"); save(fig, "eda_process")

# 6 correlation
cols = {"P": "Power", "v": "Speed", "hatch": "Hatch", "layer": "Layer", "spot": "Spot", "d50": "D50", "geom_factor": "Geom. factor", "ved": "VED", "rd": "RD"}
R = d[list(cols)].corr("spearman").to_numpy(); fig, ax = plt.subplots(figsize=(4.3, 3.7)); im = ax.imshow(R, cmap=DIV, vmin=-1, vmax=1)
for i in range(9):
    for j in range(9): ax.text(j, i, f"{R[i,j]:.2f}", ha="center", va="center", fontsize=6.5, color="w" if abs(R[i, j]) > .75 else INK)
ax.set_xticks(range(9), cols.values(), rotation=45, ha="right"); ax.set_yticks(range(9), cols.values()); ax.grid(False); ax.set_title("Spearman rank correlation"); fig.colorbar(im, shrink=.7); save(fig, "eda_corr"); facts["max_abs_corr_rd"] = float(np.abs(R[-1, :-1]).max())

# 7 replicate noise
K = ["material", "P", "v", "hatch", "layer", "spot", "d50"]; s = d.groupby(K).rd.agg(["size", "std", "min", "max", "mean"]).reset_index(); s = s[s["size"] > 1].sort_values("mean")
facts.update(settings=int(d.groupby(K).ngroups), replicated_settings=len(s), replicated_rows=int(s["size"].sum()), straddle=int(((s["min"] < 95) & (s["max"] >= 95)).sum()),
             pooled_sd=float(np.sqrt((s["std"]**2 * (s["size"] - 1)).sum() / (s["size"] - 1).sum())), median_range=float((s["max"] - s["min"]).median()))
fig, ax = plt.subplots(figsize=(7, 2.3)); x = np.arange(len(s)); st = (s["min"] < 95) & (s["max"] >= 95)
ax.vlines(x[~st], s["min"][~st], s["max"][~st], color=C[0], lw=2, label="replicates agree on the decision"); ax.vlines(x[st], s["min"][st], s["max"][st], color=C[1], lw=2, label="replicates fall on both sides of τ")
ax.axhline(TAU, color=INK, lw=1); ax.set(xlabel=f"{len(s)} process settings reported more than once", ylabel="RD range, %", xticks=[], ylim=(60, 101), title="Identical recorded inputs give different densities"); ax.legend(loc="lower right"); save(fig, "eda_noise")

# 8 split
T = pd.crosstab(d.material, [d.split, d.defect]); fig, ax = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
for a, sp in zip(ax, ("dev", "test")):
    h, D = T[(sp, 0)], T[(sp, 1)]; a.barh(range(6), h, color=C[0], height=.65, label="RD ≥ 95"); a.barh(range(6), D, left=h, color=C[1], height=.65, ec="w", label="RD < 95")
    for i in range(6): a.text(h.iloc[i] + D.iloc[i] + 3, i, f"{D.iloc[i]}/{h.iloc[i]+D.iloc[i]}", va="center", fontsize=7)
    q = d[d.split == sp]; a.set(title=f"{'Development' if sp=='dev' else 'Held-out test'}: {len(q)} rows, {q.paper.nunique()} papers", xlabel="Rows (label: defective/total)", xlim=(0, 350 if sp == "dev" else 130)); a.grid(axis="y", visible=False)
ax[0].set_yticks(range(6), T.index); ax[1].legend(loc="center right"); save(fig, "eda_split")

# 9 weights
dv = load("dev").rd.to_numpy(); o = np.argsort(dv); yy = dv[o]; fig, ax = plt.subplots(figsize=(4.6, 2.9))
for i, (w, l) in enumerate(((draft_weights(dv), "draft weight (clipped)"), (denseweight(dv, 1.), "DenseWeight, α=1"), (tail_weights(dv, 2.), "this work, w_max=2"))): ax.plot(yy, w[o], color=[C[1], C[3], C[0]][i], label=l)
ax.axvline(TAU, color=INK, lw=1); ax.set(xlim=(84, 100), xlabel="Relative density, %", ylabel="Sample weight", ylim=(0, 3.6), title="What each scheme emphasises"); ax.annotate("draft: borderline defects\nweigh less than sound parts", (94.6, .74), (84.4, .2), fontsize=7, arrowprops=dict(arrowstyle="-", color=INK2)); ax.legend(loc="upper left", bbox_to_anchor=(0, .55)); save(fig, "weights")
import json; json.dump(facts, open(TAB / "eda_facts.json", "w"), indent=1); print(json.dumps(facts, indent=1))
