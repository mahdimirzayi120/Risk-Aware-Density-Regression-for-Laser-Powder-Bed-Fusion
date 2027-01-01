"""LaTeX tables of the paper, generated from results/tables."""
import pandas as pd
from pathlib import Path
from lpbf import TAB
O = Path(__file__).resolve().parent / "tables"; R = lambda n, **k: pd.read_csv(TAB / f"{n}.csv", **k)


def w(name, spec, head, rows):
    (O / f"{name}.tex").write_text("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n" + "\n".join(r if isinstance(r, str) else " & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n")


g = lambda m, q: [f"{m.rmse:.2f}" if pd.notna(m.rmse) else "--"] + [f"{m.toe_rmse:.2f}" if pd.notna(m.toe_rmse) else "--"] + [f"{m[x]:.3f}" for x in q]
p2, p3 = R("phase2_summary", index_col=[0, 1]), R("phase3_dev_summary", index_col=[0, 1, 2]); q = ["far", "tar", "auc"]
H = ["Method"] + ["RMSE", "TOE", "FAR", "TAR", "AUC"] * 2; rows = []
for m in ("Mean", "Ridge-raw", "Ridge-RSM", "DenseWeight-Ridge", "Logistic-RSM", "KNN", "ExtraTrees"):
    rows.append([m] + g(p2.loc[("random", m)], q) + g(p2.loc[("lpo", m)], q))
rows.append("\\midrule")
for v, n in (("base", "KRR (unmodified)"), ("base + shift", "KRR + shift"), ("weights only", "weights only"), ("asymmetry only", "asymmetry only"), ("crossing only", "crossing only"), ("weights+asymmetry", "weights + asymmetry"), ("C-TDWR (full)", "\\textbf{C-TDWR (full)}")):
    rows.append([n] + g(p3.loc[("random", "KRR-RBF", v)], q) + g(p3.loc[("lpo", "KRR-RBF", v)], q))
w("dev", "l" + "r" * 10, H, ["& \\multicolumn{5}{c}{Random rows} & \\multicolumn{5}{c}{Unseen papers} \\\\", "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}"][:0] + rows)
s = (O / "dev.tex").read_text().replace("\\toprule\n", "\\toprule\n& \\multicolumn{5}{c}{Random rows (interpolation)} & \\multicolumn{5}{c}{Unseen papers} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n"); (O / "dev.tex").write_text(s)
b = R("test_bootstrap").query("ref=='KRR-RBF'").set_index(["variant", "metric"]); t = R("test_summary", index_col=0); rows = []
ci = lambda v, m, k: f"{b.loc[(v, m), 'value']:.{k}f} [{b.loc[(v, m), 'lo']:.{k}f}, {b.loc[(v, m), 'hi']:.{k}f}]"
for v, n in (("Mean", "Mean"), ("Ridge-RSM", "Ridge-RSM"), ("DenseWeight-Ridge", "DenseWeight-Ridge"), ("KNN", "KNN"), ("ExtraTrees", "ExtraTrees"), ("KRR-RBF", "KRR (unmodified)"), ("KRR+shift", "KRR + shift"), ("C-TDWR", "\\textbf{C-TDWR}"), ("C-TDWR (alpha=5)", "C-TDWR, $\\alpha{=}5$"), ("KRR+RI", "KRR + RI"), ("C-TDWR+RI (alpha=5)", "C-TDWR + RI, $\\alpha{=}5$")):
    rows.append([n, ci(v, "rmse", 2), f"{t.toe_rmse[v]:.2f}", ci(v, "far", 2), ci(v, "tar", 2), f"{t.far_macro[v]:.2f}"])
w("test", "llrllr", ["Method", "RMSE [95\\% CI]", "TOE", "FAR [95\\% CI]", "TAR [95\\% CI]", "macro FAR"], rows)
D, E = R("kshot_dev_summary", index_col=[0, 1]), R("kshot_test_summary", index_col=[0, 1]); rows = []
for k in (0, 5):
    for v, n in (("paper mean only", "paper mean only"), ("KRR", "KRR"), ("KRR+RI", "KRR + RI"), ("KRR+RI+shift", "KRR + RI + shift"), ("C-TDWR+RI (alpha=5)", "C-TDWR + RI, $\\alpha{=}5$")):
        rows.append([str(k) if v == "paper mean only" else "", n] + sum([[f"{x.loc[(k, v)].rmse:.2f}", f"{x.loc[(k, v)].far:.3f}", f"{x.loc[(k, v)].tar:.3f}", f"{x.loc[(k, v)].far_macro:.2f}"] for x in (D, E)], []))
    if k == 0: rows.append("\\midrule")
w("kshot", "ll" + "r" * 8, ["$k$", "Method"] + ["RMSE", "FAR", "TAR", "macro"] * 2, rows)
s = (O / "kshot.tex").read_text().replace("\\toprule\n", "\\toprule\n& & \\multicolumn{4}{c}{Development, unseen papers} & \\multicolumn{4}{c}{Held-out test papers} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n"); (O / "kshot.tex").write_text(s)
