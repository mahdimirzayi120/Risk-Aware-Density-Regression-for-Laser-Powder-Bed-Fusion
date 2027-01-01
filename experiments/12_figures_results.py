"""Result figures, read from results/tables and results/predictions only."""
import numpy as np
import pandas as pd
from lpbf import PRED, TAB, TAU
from lpbf.data import load
from lpbf.metrics import far_at_tar
from lpbf.plotting import *
d, t = load("dev"), load("test"); y = d.rd.to_numpy(); T = lambda n, **k: pd.read_csv(TAB / f"{n}.csv", **k)
SCH = {"random": "random rows", "setting": "new process setting", "lpo": "new paper", "loao": "new alloy"}

# P2-1 generalisation gap
m = T("phase2_summary", index_col=[0, 1]); MOD = ["Mean", "Ridge-raw", "Ridge-RSM", "DenseWeight-Ridge", "KNN", "ExtraTrees", "KRR-RBF"]
fig, ax = plt.subplots(1, 3, figsize=(7, 2.9), sharey=True)
for a, (c, l, x) in zip(ax, (("rmse", "RMSE (lower is better)", (0, 12)), ("far", "FAR (lower is better)", (0, 1.03)), ("tar", "TAR (higher is better)", (0, 1.03)))):
    for i, q in enumerate(MOD): a.plot([m.loc[("random", q), c], m.loc[("lpo", q), c]], [i, i], color=BASE, lw=1.5, zorder=1)
    for s, k, mk in (("random", C[0], "o"), ("lpo", C[1], "s")): a.scatter([m.loc[(s, q), c] for q in MOD], range(len(MOD)), s=30, color=k, marker=mk, zorder=2, label="random rows" if s == "random" else "unseen papers")
    a.set(xlabel=l, xlim=x)
ax[0].set_yticks(range(len(MOD)), MOD); ax[0].legend(loc="center right", bbox_to_anchor=(1.02,.42), fontsize=6.8); fig.suptitle("The same models, evaluated on random rows and on unseen papers", fontsize=8.5, fontweight="bold", x=.02, ha="left"); save(fig, "p2_gap")

# P2-2 predicted vs actual
P = pd.read_parquet(PRED / "phase2_oof.parquet"); fig, ax = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True)
for a, s, sd in zip(ax, ("random", "lpo"), (42, 0)):
    g = P[(P.scheme == s) & (P.seed == sd) & (P.model == "KRR-RBF")]; yy, f = y[g.row], g.f.to_numpy(); D = yy < TAU
    for i, (q, l) in enumerate(((~D, "sound part"), (D & (f >= TAU), "false acceptance"), (D & (f < TAU) & (f > yy), "over-estimated but rejected"), (D & (f <= yy), "defect, not over-estimated"))):
        a.scatter(yy[q], f[q], s=9, lw=0, alpha=.6, color=[C[0], C[1], C[2], C[6]][i], label=f"{l} ({q.sum()})")
    a.axhline(TAU, color=INK, lw=.9); a.axvline(TAU, color=INK, lw=.9); a.plot([65, 100], [65, 100], color=INK2, lw=.8, ls="--")
    a.set(xlim=(65, 100.5), ylim=(65, 100.5), xlabel="Actual RD, %", title=f"KRR, {SCH[s]}s" if s == "lpo" else "KRR, random rows"); a.legend(loc="lower right", fontsize=6.3, markerscale=1.6)
ax[0].set_ylabel("Predicted RD, %"); save(fig, "p2_pred")

# P2-3 bias by band
b = T("phase2_error_by_band"); fig, ax = plt.subplots(1, 2, figsize=(7, 2.5), sharey=True); B = ["<90", "90-95", "95-99", ">=99"]
for a, s in zip(ax, ("random", "lpo")):
    for i, q in enumerate(("Ridge-RSM", "KRR-RBF", "ExtraTrees")):
        v = b[(b.scheme == s) & (b.model == q)].set_index("band").loc[B, "bias"]; a.bar(np.arange(4) + (i - 1) * .27, v, .25, color=C[i], label=q)
    a.axhline(0, color=INK, lw=.8); a.set_xticks(range(4), ["< 90", "90–95", "95–99", "≥ 99"]); a.set(xlabel="Actual RD band, %", title="Random rows" if s == "random" else "Unseen papers")
ax[0].set_ylabel("Mean error, predicted − actual"); ax[1].legend(); save(fig, "p2_bias")

# P3-1 operating curves: loss family vs shift
S = pd.read_parquet(PRED / "phase3_surface.parquet").query("base=='KRR-RBF'"); fig, ax = plt.subplots(1, 2, figsize=(7, 2.9))
L = T("phase3_loss_surface", index_col=[0, 1, 2, 3, 4])
for a, s in zip(ax, ("random", "lpo")):
    g0 = S[(S.scheme == s) & (S.alpha == 1) & (S.gamma == 0) & (S.wmax == 1)]; R = []
    for q in np.arange(-1, 8.01, .25):
        R.append(np.mean([[np.mean((g.f - q)[y[g.row] < TAU] >= TAU), np.mean((g.f - q)[y[g.row] >= TAU] >= TAU)] for _, g in g0.groupby("seed")], 0))
    R = np.array(R); a.plot(R[:, 1], R[:, 0], color=C[1], label="unmodified KRR, shifted threshold"); a.plot(*L.loc[(s, "KRR-RBF", 1, 0, 1), ["tar", "far"]], "o", color=INK, ms=6, label="unmodified KRR, τ = 95")
    z = L.loc[(s, "KRR-RBF")].loc[(slice(None), 0.0, [1.0, 4.0]), :].reset_index()
    for w, k, mk in ((1., C[0], "o"), (4., C[2], "s")): q = z[z.wmax == w]; a.plot(q.tar, q.far, mk + "-", color=k, ms=4.5, lw=1, label=f"C-TDWR, α = 1…20, w_max = {w:g}")
    lo, hi = (.82, .97) if s == "random" else (.45, .80); a.set(xlim=(lo, hi), ylim=(.04, .2) if s == "random" else (.25, .65), xlabel="TAR (sound parts accepted)", title="Random rows" if s == "random" else "Unseen papers")
ax[0].set_ylabel("FAR (defects accepted)"); ax[0].legend(loc="upper left", fontsize=6.5); save(fig, "p3_tradeoff")

# P3-2 ablation
z = T("phase3_dev_bootstrap").query("base=='KRR-RBF' and ref=='base'"); V = ["base + shift", "crossing only", "weights only", "asymmetry only", "weights+asymmetry", "C-TDWR (full)"]
fig, ax = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)
for a, (c, l) in zip(ax, (("far", "Δ FAR"), ("tar", "Δ TAR"), ("toe_rmse", "Δ TOE-RMSE"))):
    for j, (s, k, mk) in enumerate((("random", C[0], "o"), ("lpo", C[1], "s"))):
        q = z[(z.scheme == s) & (z.metric == c)].set_index("variant").loc[V]; yy = np.arange(6) + (j - .5) * .28
        a.hlines(yy, q.diff_lo, q.diff_hi, color=k, lw=1.6); a.plot(q["diff"], yy, mk, color=k, ms=4.5, label="random rows" if s == "random" else "unseen papers")
    a.axvline(0, color=INK, lw=.9); a.set_xlabel(l + " vs unmodified KRR")
ax[0].set_yticks(range(6), V); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper right", ncols=2); ax[0].set_xticks([-.1,-.05,0]); save(fig, "p3_ablation")

# P3-3 k-shot (dev, + test when available)
have = (TAB / "kshot_test_summary.csv").exists(); src = [("kshot_dev_summary", "Development, unseen papers")] + ([("kshot_test_summary", "Held-out test papers")] if have else [])
fig, ax = plt.subplots(len(src), 3, figsize=(7, 2.5 * len(src)), sharex=True, squeeze=False)
for r, (n, l) in enumerate(src):
    q = T(n, index_col=[0, 1])
    for a, (c, lab) in zip(ax[r], (("rmse", "RMSE"), ("far", "FAR"), ("tar", "TAR"))):
        for v, k, mk in (("paper mean only", BASE, "D"), ("KRR+RI", C[0], "o"), ("KRR+RI+shift", C[1], "s"), ("C-TDWR+RI (alpha=5)", C[2], "^")):
            u = q.xs(v, level=1)[c]; a.plot(u.index, u, mk + "-", color=k, ms=4.5, lw=1.4, label=v)
        a.set(ylabel=lab, xticks=[0, 3, 5, 10]); a.set_ylim(0, None if c == "rmse" else 1.03)
    ax[r, 0].set_title(l)
for a in ax[-1]: a.set_xlabel("k calibration builds")
ax[0, 2].legend(loc="lower right", fontsize=6.3); save(fig, "p3_kshot")

# P3-4 convergence
from lpbf.ctdwr import _Dual, fit, tail_weights
from lpbf.features import frame
from lpbf.models import design
from sklearn.metrics.pairwise import rbf_kernel
A, _ = design("log", frame(d), frame(d)); pr = _Dual(rbf_kernel(A, gamma=.15), .3); fig, ax = plt.subplots(figsize=(3.4, 2.5))
for (al, g), k in zip(((2, 0), (5, 0), (20, 0), (20, 20)), (C[0], C[1], C[2], C[6])):
    h = np.array(fit(pr, y, tail_weights(y, 2.), al, g)[1]); e = (h - h[-1]) / h[-1]; ax.semilogy(range(len(e)), np.maximum(e, 1e-12), "o-", color=k, ms=4, label=f"α={al}, γ={g}")
ax.set(xlabel="IRLS iteration", ylabel="(J − J*) / J*", title="Convergence"); ax.legend(); save(fig, "p3_convergence")

if (TAB / "test_bootstrap.csv").exists():
    z = T("test_bootstrap").query("ref=='KRR-RBF'"); V = [v for v in ("Ridge-RSM", "DenseWeight-Ridge", "ExtraTrees", "KRR-RBF", "KRR+shift", "C-TDWR", "C-TDWR (alpha=5)") if v in set(z.variant)]
    fig, ax = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)
    for a, (c, l) in zip(ax, (("far", "FAR"), ("tar", "TAR"), ("rmse", "RMSE"))):
        q = z[z.metric == c].set_index("variant").loc[V]; a.hlines(range(len(V)), q.lo, q.hi, color=C[0], lw=1.6); a.plot(q.value, range(len(V)), "o", color=C[0], ms=5); a.set_xlabel(l + ", held-out test (95% CI)")
    ax[0].set_yticks(range(len(V)), V); save(fig, "p3_test")
