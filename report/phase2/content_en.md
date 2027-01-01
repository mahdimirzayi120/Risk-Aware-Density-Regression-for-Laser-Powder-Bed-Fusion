---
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


| Actual RD | Predicted | Over-estimated? | Decision | Case |
| :----------: | :----------: | :-----------------: | :---------: | :-------------------------------------------- |
| 89 | 94 | yes | reject | correct rejection with over-estimation |
| 89 | 96 | yes | accept | false acceptance (FP) |
| 97 | 94 | no | reject | false rejection (FN) |
| 97 | 98 | yes | accept | correct acceptance |

: The four decision cases, with numerical examples


In the random split, 146 of the 245 defective rows are over-estimated, but only 37 are falsely accepted.

![KRR predictions on development rows: random split (left) and unseen papers (right). Orange points are false acceptances; green points are over-estimated but correctly rejected.](p2_pred.pdf){width=95%}


## Mentor feedback and actions


| Feedback | Action |
| :---------------------------------------------- | :---------------------------------------------- |
| Separate over-estimation from false acceptance | Separate definitions, examples and counts; the FP and FN labels were removed from the loss formula. |
| State which goal is primary | FAR is primary, the size of over-estimation (TOE-RMSE) is secondary. The α term penalises size; the γ term penalises crossing τ. |
| Explain how rarity, severity, threshold and clipping combine | One closed formula that is bounded by construction (Section 5). |
| Give the final OLS/Ridge objective and the solver | Full objective and IRLS algorithm. No one-step closed form exists, but every step has one. |
| Re-check the literature | Each source was checked against a publisher page, index or repository. The proposal's third reference could not be opened and was dropped; the original S-Score paper replaces a secondary source. |
| Define the metrics mathematically | Section 4.1. |

: Phase 1 feedback and the action taken


**Changes since Phase 1.** The data, task and hypothesis are unchanged. We added KRR because a linear model cannot represent an inverted-U process window, and a threshold-shift control to separate the effect of the loss from the effect of the threshold. Two proposal statements are now narrower. The 15–40% cost reduction refers to defect classification in semiconductor metrology within a specific threshold range [15]. The S-Score is the scoring function of a prognostics challenge, not a general risk standard [16].

## Cleaning and leakage prevention

- The raw file has 1,579 rows and no missing values. "NI" in atmosphere and geometry is kept as its own category.
- Duplicates share alloy, power, speed, hatch, layer and RD. We removed 36 rows: 24 repeated across two IN718 papers and 12 repeated within one paper.
- Three pairs of "twin" papers share records or a full design. Each pair is treated as one group in every grouped split.
- The development/test split uses StratifiedGroupKFold by paper with seed 42. One test paper (6 remaining rows) was the twin of a development paper; it was moved to development before any evaluation.
- Scaling, encoding, density estimation and tuning are fitted inside each training fold.
- The exploratory work in Phase 1 used all rows, including rows that later became test rows. This needs to be disclosed to the mentor.

The figures in the next section are descriptive and show all records. No model was evaluated on test rows in this phase.

![Development set (1,227 rows, 68 papers) and held-out test set (316 rows, 17 papers). One 316L paper supplies 52 of the 80 defective test rows.](eda_split.pdf){width=92%}


## What the data show, and why the project is needed

**The target is imbalanced.** The median RD is 98.2% and the skewness is −3.84. Two thirds of the rows lie above 97%; only 9.7% lie below 90%.

![Distribution of relative density and share of each band.](eda_target.pdf){width=95%}


**Defect evidence comes from few papers.** Forty of 85 papers report nothing below 95%. This pattern is consistent with publication bias, which a meta-analysis of metal AM data also reports [8]. Ten papers hold 67% of the defective rows, so intervals have to be computed over papers, not rows.

![Concentration of defective rows across papers.](eda_publication.pdf){width=92%}


**Laboratories differ in level.** Papers explain 47% of the variance in RD; alloys explain 4%. Each paper studies a single alloy, so the two effects cannot be separated fully.

![Median and range of RD in each paper with at least five rows.](eda_papers.pdf){width=92%}


**The process response is not monotone.** With $\mathrm{VED}=P/(v\,h\,t)$, the rank correlation between VED and RD is only 0.04. The defect rate is 53% below 40 J/mm³, 13% between 100 and 150, and 29% above 300. This is consistent with lack of fusion at low energy and keyholing at high energy, although the data set does not record the defect type.

![RD against VED for the six alloys.](eda_ved.pdf){width=95%}

![Power–speed map and defect rate by VED. Between 55 and 75 J/mm³, RD ranges from 68.7% to 100%.](eda_process.pdf){width=95%}

![Spearman correlations. No single input correlates strongly with RD (maximum 0.31).](eda_corr.pdf){width=52%}


**Part of the error is irreducible with these inputs.** 158 settings are reported more than once. The pooled standard deviation of replicates is 3.6 points and comes mostly from low-density settings; the median range is 0.6. Eleven settings fall on both sides of $\tau$.

![Range of RD within replicated settings.](eda_noise.pdf){width=95%}


Defects are rare, concentrated in a few papers and more costly to miss than to over-reject. A model that only minimises global RMSE can look accurate and still accept defective parts.

# Related work and research gap


| Source | Mechanism | Evaluation setting | Difference from this project |
| :---------------- | :------------------------- | :--------------------------- | :--------------------------- |
| Steininger et al. [2] | Sample weight decreases with target density (KDE) | Synthetic data, 20 imbalanced sets, precipitation; neural networks | Symmetric: rare, very sound parts also gain weight; error direction is ignored |
| Newey and Powell [3] | Asymmetric least squares (expectiles) | Econometric theory | Asymmetry applies to all samples; ours only to defective ones |
| Bansal et al. [4]; Zhao et al. [5] | Post-hoc tuning of a regression model for asymmetric cost | Loan charge-off forecasting | Closest simple competitor; our shift control follows this idea |
| Hernández-Orallo [6] | ROC analysis for regression through a shift | Software effort estimation | Basis for comparing models at equal TAR |
| Barrionuevo et al. [1] | Collected 1,579 LPBF records | The data set used here | Asymmetric cost was not its aim |
| Mullo et al. [10] | Boosting on 673 records of 316L and AlSi10Mg | R² above 0.83 and 0.86 | Directional error cost not studied |
| Zhu et al. [11] | SVR, RF and ANN with data augmentation, IN718 | 14 experimental sets, leave-one-out CV | Uses synthetic samples; we do not |
| Yan et al. [13] | Physical model plus residual learning, 304L | 80/20 split, test R² 0.833 | Transfer to a new laboratory not measured |
| Madathil et al. [12] | Symbolic regression on physical descriptors | Argon to nitrogen transfer, R = 0.896 | One alloy family (maraging steel) |
| Monu et al. [9] | Benchmark on two 256-specimen 316L sets | Two PBF-LB systems | Illustrates how hard transfer between systems is |

: Related work


**Gap.** Among the sources we reviewed, none puts the asymmetric acceptance cost of LPBF parts into the regression loss, compares it with a threshold shift, and tests it on unseen papers. Meredig et al. [7] show that conventional validation overstates performance for materials discovery, and our protocol follows that argument. Hasan et al. [14] use cost-sensitive learning in LPBF, but to classify overheating.

**Origin of components.** Borrowed: KRR, KDE, asymmetric least squares, the shift idea. Adapted: the normalised density of DenseWeight. Ours: a one-sided weight that is bounded by construction, asymmetry restricted to defects, a threshold-crossing term with a closed-form step, and guardrail-based selection.

# Baseline methods and implementation

All models share the same rows, folds and metrics, and all density predictions are clipped to 0–100. "raw" is 13 numeric columns; "log" is the logarithm of the process variables; "RSM" is the second-order response surface of the log variables.


| Model | Objective or rule | Tuned | Reason |
| :---------------- | :---------------------- | :------------------------ | :-------------------------------- |
| Mean | Training mean | — | Floor |
| OLS-raw | Least squares | — | Uniform empirical risk |
| Ridge-raw, Ridge-RSM | Least squares with L2 penalty | λ from 0.1 to 10,000 | Unmodified base of the method (linear) |
| KRR-RBF | Ridge in kernel space | λ and kernel width, 20 settings | Unmodified base of the method (non-linear) |
| DenseWeight-Ridge | Density-weighted ridge | λ and intensity, 24 settings | Closest published method |
| KNN | Distance-weighted neighbours | k from 3 to 100 | Local baseline from the proposal |
| Logistic-RSM | Probability of being sound | C, 5 settings | Direct classification |
| ExtraTrees | Average of random trees | leaf size, 4 settings | Strong conventional comparator |

: Baselines and tuning grids


Ridge and DenseWeight, the latter as in [2], solve

$$\min_{\beta,b}\ \sum_{i=1}^{n} w_i\,(x_i^\top\beta+b-y_i)^2+\lambda\lVert\beta\rVert_2^2,\qquad w_i=\frac{\max(1-\alpha_{D}\,p'(y_i),\,\epsilon)}{\frac1n\sum_j \max(1-\alpha_{D}\,p'(y_j),\,\epsilon)},$$

where $p'$ is the KDE density scaled to $[0,1]$ and $\epsilon=10^{-6}$. Ridge uses $w_i=1$. KRR solves the same problem with $f(x)=\sum_j a_jk(x_j,x)+b$.

**Correction.** Our earlier draft used inverse density as the weight and called it DenseWeight. The table below shows that much of the poor result reported there came from this difference.


| Weighting | RMSE | TOE-RMSE | FAR | TAR | AUC |
| :------------------------------------------ | :-------: | :--------------: | :---------: | :---------: | :---------: |
| Ridge (uniform) | 4.77 | 8.99 | 0.396 | 0.863 | 0.806 |
| inverse density (draft) | 9.71 | 5.20 | 0.176 | 0.392 | 0.703 |
| DenseWeight, alpha=0.5 | 4.91 | 8.19 | 0.282 | 0.709 | 0.800 |
| DenseWeight, alpha=0.9 | 5.58 | 6.96 | 0.180 | 0.504 | 0.776 |
| DenseWeight, alpha=1.0 | 6.23 | 6.46 | 0.147 | 0.427 | 0.750 |

: Effect of the DenseWeight correction (raw features, random split, seed 42, λ = 1)


# Evaluation protocol, results and error analysis

## Metrics

With $\mathcal D=\{i:y_i<\tau\}$ and $\mathcal H=\{i:y_i\ge\tau\}$:

$$\mathrm{FAR}=\frac{1}{|\mathcal D|}\sum_{i\in\mathcal D}\mathbf 1[\hat y_i\ge\tau],\quad \mathrm{TAR}=\frac{1}{|\mathcal H|}\sum_{i\in\mathcal H}\mathbf 1[\hat y_i\ge\tau],\quad \mathrm{BAcc}=\tfrac12(1-\mathrm{FAR}+\mathrm{TAR})$$

$$\mathrm{RMSE}=\sqrt{\tfrac1n\textstyle\sum_i(\hat y_i-y_i)^2},\quad \mathrm{Tail}=\sqrt{\tfrac{1}{|\mathcal D|}\textstyle\sum_{\mathcal D}(\hat y_i-y_i)^2},\quad \mathrm{TOE}=\sqrt{\tfrac{1}{|\mathcal D|}\textstyle\sum_{\mathcal D}\max(0,\hat y_i-y_i)^2}$$

FAR is primary; lower is better. Rejecting every part gives FAR = 0, so TAR and RMSE are always reported with it. AUC measures ranking independently of the threshold.

## Protocol


| Scheme | Kept together | Question | Repeats |
| :-----------: | :--------------------------- | :-------------------------------------- | :---------------- |
| Random | nothing | Interpolation within known laboratories | 5 folds, 3 seeds |
| New setting | all replicates of a setting | Do replicates make results optimistic? | 5 folds, 3 seeds |
| Unseen paper | paper group | Transfer to a new laboratory | 5 folds, 5 seeds |
| Unseen alloy | one alloy | Transfer to a new material | 6 folds |

: Validation schemes


Hyper-parameters are tuned by 3-fold inner validation with the same grouping as the outer scheme. Metrics are computed on pooled out-of-fold predictions and averaged over seeds. In the random split, 99% of validation rows have a row from the same paper in training, and 20% have an identical setting.

## Results


| Model | RMSE | R² | Tail | TOE | FAR | TAR | BAcc | AUC |
| :----------------------- | :--------------: | :-----: | :------: | :------: | :-----------------: | :------: | :------: | :------: |
| Mean | 5.34 ± 0.00 | 0.00 | 11.04 | 11.04 | 1.000 ± 0.000 | 1.000 | 0.500 | 0.469 |
| OLS-raw | 4.69 ± 0.05 | 0.23 | 9.07 | 8.93 | 0.392 ± 0.019 | 0.856 | 0.732 | 0.806 |
| Ridge-raw | 4.71 ± 0.04 | 0.22 | 9.14 | 9.00 | 0.400 ± 0.015 | 0.862 | 0.731 | 0.804 |
| Ridge-RSM | 3.59 ± 0.05 | 0.55 | 6.31 | 5.90 | 0.290 ± 0.011 | 0.878 | 0.794 | 0.870 |
| DenseWeight-Ridge | 3.65 ± 0.05 | 0.53 | 5.85 | 5.29 | 0.226 ± 0.024 | 0.836 | 0.805 | 0.867 |
| Logistic-RSM | — | — | — | — | 0.419 ± 0.024 | 0.960 | 0.770 | 0.888 |
| KNN | 2.55 ± 0.12 | 0.77 | 5.17 | 4.56 | 0.201 ± 0.009 | 0.963 | 0.881 | 0.951 |
| ExtraTrees | 2.35 ± 0.17 | 0.81 | 4.52 | 4.01 | 0.166 ± 0.010 | 0.955 | 0.894 | 0.958 |
| KRR-RBF | 1.91 ± 0.07 | 0.87 | 3.57 | 3.11 | 0.151 ± 0.008 | 0.956 | 0.903 | 0.952 |

: Random split: 1,227 development rows, 245 defective (mean ± SD over seeds)


| Model | RMSE | R² | Tail | TOE | FAR | TAR | BAcc | AUC |
| :---------------------- | :---------------: | :------: | :------: | :------: | :----------------: | :------: | :------: | :------: |
| Mean | 5.40 ± 0.04 | -0.02 | 11.13 | 11.13 | 1.000 ± 0.000 | 1.000 | 0.500 | 0.410 |
| OLS-raw | 10.17 ± 0.29 | -2.63 | 10.50 | 10.37 | 0.569 ± 0.064 | 0.659 | 0.545 | 0.552 |
| Ridge-raw | 6.44 ± 1.34 | -0.51 | 11.18 | 11.18 | 0.976 ± 0.031 | 0.989 | 0.506 | 0.472 |
| Ridge-RSM | 6.51 ± 2.50 | -0.66 | 11.03 | 10.97 | 0.914 ± 0.037 | 0.931 | 0.509 | 0.513 |
| DenseWeight-Ridge | 6.75 ± 2.73 | -0.81 | 10.46 | 10.38 | 0.783 ± 0.071 | 0.822 | 0.519 | 0.497 |
| Logistic-RSM | — | — | — | — | 0.994 ± 0.002 | 0.994 | 0.500 | 0.498 |
| KNN | 5.37 ± 0.12 | -0.01 | 11.29 | 11.29 | 0.889 ± 0.047 | 0.951 | 0.531 | 0.568 |
| ExtraTrees | 5.22 ± 0.27 | 0.04 | 10.09 | 9.89 | 0.711 ± 0.049 | 0.870 | 0.580 | 0.680 |
| KRR-RBF | 5.53 ± 0.46 | -0.08 | 9.49 | 9.47 | 0.562 ± 0.033 | 0.750 | 0.594 | 0.665 |

: Unseen papers, same rows

![From random rows to unseen papers.](p2_gap.pdf){width=95%}


- **Within known laboratories a classical kernel model is sufficient.** KRR has lower RMSE and FAR than ExtraTrees, and less than half the FAR of Ridge-raw.
- **On unseen papers the accuracy almost disappears.** The best R² is 0.04. Tuned linear models choose very strong regularisation and fall back towards the mean, which is why their FAR is close to one.
- **Uncertainty is large.** The paper-bootstrap 95% interval for the FAR of KRR on unseen papers is 0.39 to 0.69.

When only settings are held out, KRR keeps RMSE 2.12 and FAR 0.158. Replicates therefore explain little of the gap; the change of laboratory explains most of it.

## Error analysis

![Mean error by band of actual density.](p2_bias.pdf){width=92%}


Low densities are over-estimated and high densities under-estimated in both schemes. For KRR the bias below 90% grows from 2.1 points (random) to 11.3 points (unseen papers), and 44% of critical parts are accepted. This supports the hypothesised limitation. Part of the pattern is ordinary regression to the mean, because the bands are defined on the actual value.

On unseen papers the FAR of KRR is 0.31 for IN718 and 0.90 for CuCrZr. These alloys have only 15 and 18 defective rows, so the contrast is not conclusive.

## Does nominal chemistry help?

We added the nominal content of 24 elements and seven physical descriptors. With one fixed composition per alloy, the centred composition matrix has rank 5, so an additive linear model cannot learn more from it than from the alloy label.


| Model | Alloy code | Random RMSE | Random FAR | Paper RMSE | Paper FAR | Alloy RMSE | Alloy FAR |
| :---------: | :---------------------- | :-----------: | :----------: | :----------: | :---------: | :----------: | :---------: |
| Ridge-RSM | none | 3.59 | 0.291 | 6.59 | 0.850 | 6.86 | 0.906 |
| Ridge-RSM | one-hot | 3.59 | 0.290 | 6.74 | 0.850 | 6.78 | 0.902 |
| Ridge-RSM | composition | 3.59 | 0.293 | 6.80 | 0.879 | 6.84 | 0.951 |
| Ridge-RSM | one-hot × process | 3.31 | 0.227 | 5.54 | 0.869 | 6.47 | 0.906 |
| Ridge-RSM | descriptors × process | 3.30 | 0.233 | 5.52 | 0.926 | 5.34 | 0.996 |
| KRR-RBF | none | 2.43 | 0.169 | 5.83 | 0.580 | 5.41 | 0.571 |
| KRR-RBF | one-hot | 2.35 | 0.165 | 5.63 | 0.584 | 6.27 | 0.494 |
| KRR-RBF | composition | 2.32 | 0.161 | 5.53 | 0.517 | 7.97 | 0.008 |
| KRR-RBF | descriptors | 2.32 | 0.166 | 5.56 | 0.530 | 6.33 | 0.392 |

: Alloy encoding (RMSE and FAR in each scheme)


The gain in our earlier draft came from alloy–process interactions, not from chemistry: interactions with the plain label give the same gain. The very low FAR of KRR with composition on unseen alloys is not a success either, because its TAR is 0.08.

# Optional preparation for Phase 3

With $r_i=f(x_i)-y_i$ and $D_i=\mathbf 1[y_i<\tau]$, C-TDWR minimises

$$J(f)=\sum_i w_i\bigl[1+(\alpha-1)D_i\mathbf 1(r_i>0)\bigr]r_i^2+\gamma\sum_i D_i\max(0,f(x_i)-\tau)^2+\lambda\lVert f\rVert^2,$$

$$w_i=1+(w_{\max}-1)D_i\bigl[\rho\,(1-p'(y_i))+(1-\rho)\,s_i\bigr],\qquad s_i=\min\!\left(1,\max\!\left(0,\tfrac{\tau-y_i}{\tau-\tau_c}\right)\right).$$

Rarity and severity both lie in $[0,1]$, hence $1\le w_i\le w_{\max}$ without clipping. The draft weight had two faults: it was saturated at 2 for every part below 92%, and it gave parts between 94% and 95% an average weight of 0.80, below that of a sound part.

![Sample weight under three schemes.](weights.pdf){width=55%}


$J$ is convex and, for $\lambda>0$, has a unique minimiser. The effective weight depends on the sign of the error, so the standard weighted-ridge solution is valid only for fixed signs. With fixed active sets, each step is a weighted ridge problem with a closed form:

$$c_i=w_ia_i+\gamma B_i,\qquad z_i=(w_ia_iy_i+\gamma B_i\tau)/c_i,\qquad B_i=D_i\mathbf 1[f(x_i)>\tau],$$

where $a_i=\alpha$ for over-estimated defects and 1 otherwise. We iterate this step (IRLS) and halve it if $J$ does not decrease. In a control run the final $J$ matched L-BFGS to more than ten significant digits after five steps.


| α | RMSE | TOE | FAR | TAR | RMSE | TOE | FAR | TAR |
| :-----: | :---------: | :---------: | :------------: | :------------: | :---------: | :---------: | :------------: | :------------: |
| 1 | 1.89 | 2.92 | 0.147 | 0.948 | 5.67 | 9.01 | 0.452 | 0.686 |
| 2 | 1.93 | 2.74 | 0.132 | 0.943 | 5.91 | 8.57 | 0.370 | 0.618 |
| 5 | 2.00 | 2.63 | 0.121 | 0.933 | 6.24 | 8.14 | 0.312 | 0.555 |
| 10 | 2.06 | 2.59 | 0.107 | 0.929 | 6.46 | 7.93 | 0.289 | 0.521 |
| 20 | 2.10 | 2.58 | 0.105 | 0.925 | 6.64 | 7.79 | 0.265 | 0.496 |

: Development pilot: KRR with the C-TDWR loss, w_max = 2, γ = 0 (left: random; right: unseen papers)


Larger α lowers FAR in both schemes but also lowers TAR, steeply on unseen papers. Phase 3 therefore selects α under TAR and RMSE guardrails, compares it with a plain shift, runs an ablation, and opens the test set once.

**Limitations.** Density was measured by different methods. Publication bias means the defect rate here is not a production rate. Paper and alloy are confounded, so neither effect can be read causally. The data file does not define the geometric factor; check it against the source paper.

# Team contributions in Phase 2

*To be completed by the team from the work each member actually did.*

| Member | Contribution |
| :---------------------------------------------------- | :---------------------------------------- |
| Fatemeh Asghari | [to be completed] |
| Mohammad Mahdi Mirzaei | [to be completed] |
| Abolfazl Nateghi | [to be completed] |
| Amirali Ghassa | [to be completed] |

# References {-}

1. Barrionuevo, G. O., La Fé-Perdomo, I., Ramos-Grez, J. A. (2025). Laser powder bed fusion dataset for relative density prediction of commercial metallic alloys. *Scientific Data*, 12, 375. <https://doi.org/10.1038/s41597-025-04576-x>
2. Steininger, M., Kobs, K., Davidson, P., Krause, A., Hotho, A. (2021). Density-based weighting for imbalanced regression. *Machine Learning*, 110, 2187–2211. <https://doi.org/10.1007/s10994-021-06023-5>
3. Newey, W. K., Powell, J. L. (1987). Asymmetric least squares estimation and testing. *Econometrica*, 55(4), 819–847. <https://doi.org/10.2307/1911031>
4. Bansal, G., Sinha, A. P., Zhao, H. (2008). Tuning data mining methods for cost-sensitive regression: a study in loan charge-off forecasting. *Journal of Management Information Systems*, 25(3), 315–336. <https://doi.org/10.2753/MIS0742-1222250309>
5. Zhao, H., Sinha, A. P., Bansal, G. (2011). An extended tuning method for cost-sensitive regression and forecasting. *Decision Support Systems*, 51(3), 372–383. <https://doi.org/10.1016/j.dss.2011.01.003>
6. Hernández-Orallo, J. (2013). ROC curves for regression. *Pattern Recognition*, 46(12), 3395–3411. <https://doi.org/10.1016/j.patcog.2013.06.014>
7. Meredig, B., et al. (2018). Can machine learning identify the next high-temperature superconductor? Examining extrapolation performance for materials discovery. *Molecular Systems Design & Engineering*, 3, 819. <https://doi.org/10.1039/C8ME00012C>
8. Wong, R., Tran, A., Dovgyy, B., Santos Maldonado, C., Pham, M.-S. (2023). Meta-analysis of literature data in metal additive manufacturing: What can we (and the machine) learn from reported data? <https://arxiv.org/abs/2308.16621>
9. Monu, M. C. C., et al. (2026). ESAFORM Benchmark 2025: predicting stainless steel PBF-LB part density. *International Journal of Material Forming*, 19, 31. <https://doi.org/10.1007/s12289-026-01995-y>
10. Mullo, J. L., et al. (2025). Predicting the relative density of stainless steel and aluminum alloys manufactured by L-PBF using machine learning. *J. Manuf. Mater. Process.*, 9, 185. <https://doi.org/10.3390/jmmp9060185>
11. Zhu, L., et al. (2026). Research on density prediction of laser powder bed fusion process parameters for IN718 nickel-based superalloy based on machine learning. *Materials*, 19, 2455. <https://doi.org/10.3390/ma19122455>
12. Puthanveettil Madathil, A., Bylya, O., Sherlock, A. (2026). A physics informed machine learning framework towards density prediction of additively manufactured components. *Key Engineering Materials*, 1047, 73–82. <https://doi.org/10.4028/p-VVwf5P>
13. Yan, Z., et al. (2026). Machine learning for density prediction and process development of large layer thickness LPBF 304L stainless steel and its mechanical impacts. *Computers, Materials & Continua*, 88(2), 20. <https://doi.org/10.32604/cmc.2026.079204>
14. Hasan, N., Saha, A. K., Wessman, A., Shafae, M. (2024). Machine learning-based layer-wise detection of overheating anomaly in LPBF using photodiode data. *Manufacturing Letters*, 41, 1423–1431. <https://arxiv.org/abs/2403.13861>
15. Barnes, B. M., Henn, M.-A. (2023). Addressing misclassification costs in machine learning through asymmetric loss functions. *Proc. SPIE*, 12496. <https://doi.org/10.1117/12.2662027>
16. Saxena, A., Goebel, K., Simon, D., Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *Int. Conf. on Prognostics and Health Management*. <https://doi.org/10.1109/PHM.2008.4711414>
