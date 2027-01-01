import subprocess
from pathlib import Path
import sys; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H.parents[1] / "src")]
import tables_md as T
fig = lambda f, w, c: f"![{c}]({f}.pdf){{width={w}}}\n\n"
tab = lambda c, t: f"\n{t}\n\n: {c}\n\n"
C = ["Model", "RMSE", "R²", "Tail", "TOE", "FAR", "TAR", "BAcc", "AUC"]
B = r"""---
title: "Risk-Aware Regression for Imbalanced Laser Powder Bed Fusion Data"
subtitle: "Machine Learning Final Project, Phase 2 Report"
author:
- "Fatemeh Asghari (810704001), Mohammad Mahdi Mirzaei (159405018)"
- "Abolfazl Nateghi (810105238), Amirali Ghassa (810705007)"
- "Graduate level, University of Tehran, Fall 2026. Assigned mentor: Faezeh Mozaffari"
geometry: margin=2.3cm
fontsize: 11pt
mainfont: "Liberation Serif"
numbersections: true
colorlinks: true
header-includes:
- \usepackage{etoolbox,booktabs,caption,float,needspace}
- \BeforeBeginEnvironment{longtable}{\needspace{13\baselineskip}}
- \floatplacement{figure}{H}
- \captionsetup{font=small,labelfont=bf}
- \AtBeginEnvironment{longtable}{\footnotesize\renewcommand{\arraystretch}{1.15}}

---

**Summary.** We predict the relative density (RD) of LPBF parts and want defective parts to be accepted as rarely as possible. This phase fixes the data, the protocol and the baselines. All model results use development rows only.

- **Data.** 1,543 distinct records from 85 papers; 21.1% have RD below 95%. Forty papers report no build below 95%, and five papers hold 45% of all defective rows.
- **Main finding.** The best baseline, RBF kernel ridge (KRR), reaches RMSE 1.91 and FAR 0.151 on random rows. On unseen papers the same model gives RMSE 5.53 and FAR 0.562, while predicting a constant mean gives RMSE 5.40.
- **Consequence for Phase 3.** Low-density parts are over-estimated, as hypothesised. A large share of the error, however, is a difference in level between laboratories, which a loss function alone does not correct.

# Updated problem, Phase 1 feedback and data pipeline

## Task

The inputs are laser power, scan speed, hatch, layer thickness, spot size, D50, geometric factor, alloy, density measurement method, atmosphere and specimen geometry. The output $\hat y=f(x)$ is RD in percent. A part is accepted when $\hat y\ge\tau$, with the fixed engineering threshold $\tau=95$. The critical limit is $\tau_c=90$.

**Research question.** Does one-sided, bounded weighting with an asymmetric penalty reduce false acceptance by more than a simple shift of the acceptance threshold does, and does the effect survive on papers the model has not seen?

## Over-estimation is not false acceptance

Over-estimation means $\hat y>y$. False acceptance means $y<\tau$ and $\hat y\ge\tau$. Every false acceptance is an over-estimation; the converse does not hold.

""" + tab("The four decision cases, with numerical examples", T.md(["Actual RD", "Predicted", "Over-estimated?", "Decision", "Case"], [[89, 94, "yes", "reject", "correct rejection with over-estimation"], [89, 96, "yes", "accept", "false acceptance (FP)"], [97, 94, "no", "reject", "false rejection (FN)"], [97, 98, "yes", "accept", "correct acceptance"]])) + r"""
In the random split, 146 of the 245 defective rows are over-estimated, but only 37 are falsely accepted.

""" + fig("p2_pred", "95%", "KRR predictions on development rows: random split (left) and unseen papers (right). Orange points are false acceptances; green points are over-estimated but correctly rejected.") + r"""
## Mentor feedback and actions

""" + tab("Phase 1 feedback and the action taken", T.md(["Feedback", "Action"], [["Separate over-estimation from false acceptance", "Separate definitions, examples and counts; the FP and FN labels were removed from the loss formula."], ["State which goal is primary", "FAR is primary, the size of over-estimation (TOE-RMSE) is secondary. The α term penalises size; the γ term penalises crossing τ."], ["Explain how rarity, severity, threshold and clipping combine", "One closed formula that is bounded by construction (Section 5)."], ["Give the final OLS/Ridge objective and the solver", "Full objective and IRLS algorithm. No one-step closed form exists, but every step has one."], ["Re-check the literature", "Each source was checked against a publisher page, index or repository. The proposal's third reference could not be opened and was dropped; the original S-Score paper replaces a secondary source."], ["Define the metrics mathematically", "Section 4.1."]])) + r"""
**Changes since Phase 1.** The data, task and hypothesis are unchanged. We added KRR because a linear model cannot represent an inverted-U process window, and a threshold-shift control to separate the effect of the loss from the effect of the threshold. Two proposal statements are now narrower. The 15–40% cost reduction refers to defect classification in semiconductor metrology within a specific threshold range [15]. The S-Score is the scoring function of a prognostics challenge, not a general risk standard [16].

## Cleaning and leakage prevention

- The raw file has 1,579 rows and no missing values. "NI" in atmosphere and geometry is kept as its own category.
- Duplicates share alloy, power, speed, hatch, layer and RD. We removed 36 rows: 24 repeated across two IN718 papers and 12 repeated within one paper.
- Three pairs of "twin" papers share records or a full design. Each pair is treated as one group in every grouped split.
- The development/test split uses StratifiedGroupKFold by paper with seed 42. One test paper (6 remaining rows) was the twin of a development paper; it was moved to development before any evaluation.
- Scaling, encoding, density estimation and tuning are fitted inside each training fold.
- The exploratory work in Phase 1 used all rows, including rows that later became test rows. This needs to be disclosed to the mentor.

The figures in the next section are descriptive and show all records. No model was evaluated on test rows in this phase.

""" + fig("eda_split", "92%", "Development set (1,227 rows, 68 papers) and held-out test set (316 rows, 17 papers). One 316L paper supplies 52 of the 80 defective test rows.") + r"""
## What the data show, and why the project is needed

**The target is imbalanced.** The median RD is 98.2% and the skewness is −3.84. Two thirds of the rows lie above 97%; only 9.7% lie below 90%.

""" + fig("eda_target", "95%", "Distribution of relative density and share of each band.") + r"""
**Defect evidence comes from few papers.** Forty of 85 papers report nothing below 95%. This pattern is consistent with publication bias, which a meta-analysis of metal AM data also reports [8]. Ten papers hold 67% of the defective rows, so intervals have to be computed over papers, not rows.

""" + fig("eda_publication", "92%", "Concentration of defective rows across papers.") + r"""
**Laboratories differ in level.** Papers explain 47% of the variance in RD; alloys explain 4%. Each paper studies a single alloy, so the two effects cannot be separated fully.

""" + fig("eda_papers", "92%", "Median and range of RD in each paper with at least five rows.") + r"""
**The process response is not monotone.** With $\mathrm{VED}=P/(v\,h\,t)$, the rank correlation between VED and RD is only 0.04. The defect rate is 53% below 40 J/mm³, 13% between 100 and 150, and 29% above 300. This is consistent with lack of fusion at low energy and keyholing at high energy, although the data set does not record the defect type.

""" + fig("eda_ved", "95%", "RD against VED for the six alloys.") + fig("eda_process", "95%", "Power–speed map and defect rate by VED. Between 55 and 75 J/mm³, RD ranges from 68.7% to 100%.") + fig("eda_corr", "52%", "Spearman correlations. No single input correlates strongly with RD (maximum 0.31).") + r"""
**Part of the error is irreducible with these inputs.** 158 settings are reported more than once. The pooled standard deviation of replicates is 3.6 points and comes mostly from low-density settings; the median range is 0.6. Eleven settings fall on both sides of $\tau$.

""" + fig("eda_noise", "95%", "Range of RD within replicated settings.") + r"""
Defects are rare, concentrated in a few papers and more costly to miss than to over-reject. A model that only minimises global RMSE can look accurate and still accept defective parts.

# Related work and research gap

""" + tab("Related work", T.md(["Source", "Mechanism", "Evaluation setting", "Difference from this project"], [
 ["Steininger et al. [2]", "Sample weight decreases with target density (KDE)", "Synthetic data, 20 imbalanced sets, precipitation; neural networks", "Symmetric: rare, very sound parts also gain weight; error direction is ignored"],
 ["Newey and Powell [3]", "Asymmetric least squares (expectiles)", "Econometric theory", "Asymmetry applies to all samples; ours only to defective ones"],
 ["Bansal et al. [4]; Zhao et al. [5]", "Post-hoc tuning of a regression model for asymmetric cost", "Loan charge-off forecasting", "Closest simple competitor; our shift control follows this idea"],
 ["Hernández-Orallo [6]", "ROC analysis for regression through a shift", "Software effort estimation", "Basis for comparing models at equal TAR"],
 ["Barrionuevo et al. [1]", "Collected 1,579 LPBF records", "The data set used here", "Asymmetric cost was not its aim"],
 ["Mullo et al. [10]", "Boosting on 673 records of 316L and AlSi10Mg", "R² above 0.83 and 0.86", "Directional error cost not studied"],
 ["Zhu et al. [11]", "SVR, RF and ANN with data augmentation, IN718", "14 experimental sets, leave-one-out CV", "Uses synthetic samples; we do not"],
 ["Yan et al. [13]", "Physical model plus residual learning, 304L", "80/20 split, test R² 0.833", "Transfer to a new laboratory not measured"],
 ["Madathil et al. [12]", "Symbolic regression on physical descriptors", "Argon to nitrogen transfer, R = 0.896", "One alloy family (maraging steel)"],
 ["Monu et al. [9]", "Benchmark on two 256-specimen 316L sets", "Two PBF-LB systems", "Illustrates how hard transfer between systems is"]])) + r"""
**Gap.** Among the sources we reviewed, none puts the asymmetric acceptance cost of LPBF parts into the regression loss, compares it with a threshold shift, and tests it on unseen papers. Meredig et al. [7] show that conventional validation overstates performance for materials discovery, and our protocol follows that argument. Hasan et al. [14] use cost-sensitive learning in LPBF, but to classify overheating.

**Origin of components.** Borrowed: KRR, KDE, asymmetric least squares, the shift idea. Adapted: the normalised density of DenseWeight. Ours: a one-sided weight that is bounded by construction, asymmetry restricted to defects, a threshold-crossing term with a closed-form step, and guardrail-based selection.

# Baseline methods and implementation

All models share the same rows, folds and metrics, and all density predictions are clipped to 0–100. "raw" is 13 numeric columns; "log" is the logarithm of the process variables; "RSM" is the second-order response surface of the log variables.

""" + tab("Baselines and tuning grids", T.md(["Model", "Objective or rule", "Tuned", "Reason"], [["Mean", "Training mean", "—", "Floor"], ["OLS-raw", "Least squares", "—", "Uniform empirical risk"], ["Ridge-raw, Ridge-RSM", "Least squares with L2 penalty", "λ from 0.1 to 10,000", "Unmodified base of the method (linear)"], ["KRR-RBF", "Ridge in kernel space", "λ and kernel width, 20 settings", "Unmodified base of the method (non-linear)"], ["DenseWeight-Ridge", "Density-weighted ridge", "λ and intensity, 24 settings", "Closest published method"], ["KNN", "Distance-weighted neighbours", "k from 3 to 100", "Local baseline from the proposal"], ["Logistic-RSM", "Probability of being sound", "C, 5 settings", "Direct classification"], ["ExtraTrees", "Average of random trees", "leaf size, 4 settings", "Strong conventional comparator"]])) + r"""
Ridge and DenseWeight, the latter as in [2], solve

$$\min_{\beta,b}\ \sum_{i=1}^{n} w_i\,(x_i^\top\beta+b-y_i)^2+\lambda\lVert\beta\rVert_2^2,\qquad w_i=\frac{\max(1-\alpha_{D}\,p'(y_i),\,\epsilon)}{\frac1n\sum_j \max(1-\alpha_{D}\,p'(y_j),\,\epsilon)},$$

where $p'$ is the KDE density scaled to $[0,1]$ and $\epsilon=10^{-6}$. Ridge uses $w_i=1$. KRR solves the same problem with $f(x)=\sum_j a_jk(x_j,x)+b$.

**Correction.** Our earlier draft used inverse density as the weight and called it DenseWeight. The table below shows that much of the poor result reported there came from this difference.

""" + tab("Effect of the DenseWeight correction (raw features, random split, seed 42, λ = 1)", T.audit(["Weighting", "RMSE", "TOE-RMSE", "FAR", "TAR", "AUC"])) + r"""
# Evaluation protocol, results and error analysis

## Metrics

With $\mathcal D=\{i:y_i<\tau\}$ and $\mathcal H=\{i:y_i\ge\tau\}$:

$$\mathrm{FAR}=\frac{1}{|\mathcal D|}\sum_{i\in\mathcal D}\mathbf 1[\hat y_i\ge\tau],\quad \mathrm{TAR}=\frac{1}{|\mathcal H|}\sum_{i\in\mathcal H}\mathbf 1[\hat y_i\ge\tau],\quad \mathrm{BAcc}=\tfrac12(1-\mathrm{FAR}+\mathrm{TAR})$$

$$\mathrm{RMSE}=\sqrt{\tfrac1n\textstyle\sum_i(\hat y_i-y_i)^2},\quad \mathrm{Tail}=\sqrt{\tfrac{1}{|\mathcal D|}\textstyle\sum_{\mathcal D}(\hat y_i-y_i)^2},\quad \mathrm{TOE}=\sqrt{\tfrac{1}{|\mathcal D|}\textstyle\sum_{\mathcal D}\max(0,\hat y_i-y_i)^2}$$

FAR is primary; lower is better. Rejecting every part gives FAR = 0, so TAR and RMSE are always reported with it. AUC measures ranking independently of the threshold.

## Protocol

""" + tab("Validation schemes", T.md(["Scheme", "Kept together", "Question", "Repeats"], [["Random", "nothing", "Interpolation within known laboratories", "5 folds, 3 seeds"], ["New setting", "all replicates of a setting", "Do replicates make results optimistic?", "5 folds, 3 seeds"], ["Unseen paper", "paper group", "Transfer to a new laboratory", "5 folds, 5 seeds"], ["Unseen alloy", "one alloy", "Transfer to a new material", "6 folds"]])) + r"""
Hyper-parameters are tuned by 3-fold inner validation with the same grouping as the outer scheme. Metrics are computed on pooled out-of-fold predictions and averaged over seeds. In the random split, 99% of validation rows have a row from the same paper in training, and 20% have an identical setting.

## Results

""" + tab("Random split: 1,227 development rows, 245 defective (mean ± SD over seeds)", T.baselines("random", C)) + tab("Unseen papers, same rows", T.baselines("lpo", C)) + fig("p2_gap", "95%", "From random rows to unseen papers.") + r"""
- **Within known laboratories a classical kernel model is sufficient.** KRR has lower RMSE and FAR than ExtraTrees, and less than half the FAR of Ridge-raw.
- **On unseen papers the accuracy almost disappears.** The best R² is 0.04. Tuned linear models choose very strong regularisation and fall back towards the mean, which is why their FAR is close to one.
- **Uncertainty is large.** The paper-bootstrap 95% interval for the FAR of KRR on unseen papers is 0.39 to 0.69.

When only settings are held out, KRR keeps RMSE 2.12 and FAR 0.158. Replicates therefore explain little of the gap; the change of laboratory explains most of it.

## Error analysis

""" + fig("p2_bias", "92%", "Mean error by band of actual density.") + r"""
Low densities are over-estimated and high densities under-estimated in both schemes. For KRR the bias below 90% grows from 2.1 points (random) to 11.3 points (unseen papers), and 44% of critical parts are accepted. This supports the hypothesised limitation. Part of the pattern is ordinary regression to the mean, because the bands are defined on the actual value.

On unseen papers the FAR of KRR is 0.31 for IN718 and 0.90 for CuCrZr. These alloys have only 15 and 18 defective rows, so the contrast is not conclusive.

## Does nominal chemistry help?

We added the nominal content of 24 elements and seven physical descriptors. With one fixed composition per alloy, the centred composition matrix has rank 5, so an additive linear model cannot learn more from it than from the alloy label.

""" + tab("Alloy encoding (RMSE and FAR in each scheme)", T.composition(["Model", "Alloy code", "Random RMSE", "Random FAR", "Paper RMSE", "Paper FAR", "Alloy RMSE", "Alloy FAR"])) + r"""
The gain in our earlier draft came from alloy–process interactions, not from chemistry: interactions with the plain label give the same gain. The very low FAR of KRR with composition on unseen alloys is not a success either, because its TAR is 0.08.

# Optional preparation for Phase 3

With $r_i=f(x_i)-y_i$ and $D_i=\mathbf 1[y_i<\tau]$, C-TDWR minimises

$$J(f)=\sum_i w_i\bigl[1+(\alpha-1)D_i\mathbf 1(r_i>0)\bigr]r_i^2+\gamma\sum_i D_i\max(0,f(x_i)-\tau)^2+\lambda\lVert f\rVert^2,$$

$$w_i=1+(w_{\max}-1)D_i\bigl[\rho\,(1-p'(y_i))+(1-\rho)\,s_i\bigr],\qquad s_i=\min\!\left(1,\max\!\left(0,\tfrac{\tau-y_i}{\tau-\tau_c}\right)\right).$$

Rarity and severity both lie in $[0,1]$, hence $1\le w_i\le w_{\max}$ without clipping. The draft weight had two faults: it was saturated at 2 for every part below 92%, and it gave parts between 94% and 95% an average weight of 0.80, below that of a sound part.

""" + fig("weights", "55%", "Sample weight under three schemes.") + r"""
$J$ is convex and, for $\lambda>0$, has a unique minimiser. The effective weight depends on the sign of the error, so the standard weighted-ridge solution is valid only for fixed signs. With fixed active sets, each step is a weighted ridge problem with a closed form:

$$c_i=w_ia_i+\gamma B_i,\qquad z_i=(w_ia_iy_i+\gamma B_i\tau)/c_i,\qquad B_i=D_i\mathbf 1[f(x_i)>\tau],$$

where $a_i=\alpha$ for over-estimated defects and 1 otherwise. We iterate this step (IRLS) and halve it if $J$ does not decrease. In a control run the final $J$ matched L-BFGS to more than ten significant digits after five steps.

""" + tab("Development pilot: KRR with the C-TDWR loss, w_max = 2, γ = 0 (left: random; right: unseen papers)", T.pilot(["α", "RMSE", "TOE", "FAR", "TAR", "RMSE", "TOE", "FAR", "TAR"])) + r"""
Larger α lowers FAR in both schemes but also lowers TAR, steeply on unseen papers. Phase 3 therefore selects α under TAR and RMSE guardrails, compares it with a plain shift, runs an ablation, and opens the test set once.

**Limitations.** Density was measured by different methods. Publication bias means the defect rate here is not a production rate. Paper and alloy are confounded, so neither effect can be read causally. The data file does not define the geometric factor; check it against the source paper.

# Team contributions in Phase 2

*To be completed by the team from the work each member actually did.*

""" + T.md(["Member", "Contribution"], [[n, "[to be completed]"] for n in ("Fatemeh Asghari", "Mohammad Mahdi Mirzaei", "Abolfazl Nateghi", "Amirali Ghassa")]) + "\n\n# References {-}\n\n" + (H / "refs.md").read_text()
(H / "content_en.md").write_text(B)
r = subprocess.run(["pandoc", str(H / "content_en.md"), "-f", "markdown+tex_math_dollars", "--pdf-engine=xelatex", "--resource-path", str(H.parents[1] / "results/figures"), "-o", str(H / "Phase2_Report_EN.pdf")], capture_output=True, text=True); print(r.stderr[-1500:])
