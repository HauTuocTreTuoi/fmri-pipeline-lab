# Results by experiment

[Walkthrough](README.md) · [Original report](reading/NYU_fMRI_Reproducibility_Report.pdf) · [Figure guide](reading/Research_companion.pdf) · [Analysis code](code/README.md) · [Project home](../../README.md)

[NYU 226](#nyu-226) · [Selection](#selection) · [Original 40](#original-40) · [Agreement](#agreement) · [UMAP](#umap) · [Numerical controls](#numerical-controls) · [Tuning](#tuning) · [Run index](#experiment-records)

All results are from the ADHD-200 project. The archived study used group CanICA and its original PDE solver. The public implementation uses fMRIPrep derivatives, 100 cortical parcels, group PCA and an independent solver. The two 40-person samples differ. The [cohort table](README.md#cohorts) gives frame counts and overlap. These are exploratory analyses.

## NYU 226

**Question.** How do two PDE coefficients compare with correlations in the larger archive? We used the same 123 ADHD participants and 103 controls in each of 200 stratified five-fold partitions. All four feature sets use the same partition at each seed. Participant-level features were frozen for this replay.

| Feature set | Mean fold accuracy | Correct / 45,200 | Pooled accuracy | Mean ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| All 210 correlation entries | 57.12% | 25,817 | 57.12% | 0.555 |
| Two PDE coefficients | 51.94% | 23,476 | 51.94% | 0.491 |
| Correlations selected within training folds | 53.87% | 24,349 | 53.87% | 0.545 |
| 39 correlations selected using all labels* | 72.20% | 32,634 | 72.20% | 0.804 |

\* The feature ranking used labels of participants later evaluated. This biased comparison is included to measure the effect of leakage. It should be excluded when selecting the best model.

![Paired panels show means and middle 95 percent of split scores for accuracy and ROC AUC](figures/nyu.png)

Each point is a mean. Lines span the 2.5th to 97.5th percentiles across partitions of the same people. They show split sensitivity, not population confidence intervals. The vertical references are majority prediction (54.42%) and chance ranking (0.5). The hollow point is the biased analysis.

**Accuracy** equals (true positives + true negatives) divided by the number of test cases. The archived method first averaged the five fold accuracies, then averaged over partitions. Pooled accuracy gives every test appearance equal weight. The folds contain 45 or 46 participants, so the definitions can differ slightly. They agree to two decimal places here.

**ROC AUC** uses the probability of ADHD from each held-out model. We pooled the five held-out folds within each repeat, calculated the area once and averaged the 200 areas. This avoids comparing unrelated probabilities across repetitions. The support vector classifier's labels and probabilities are separate outputs.

![Four ROC curves for 226 archived participants, with the same 0 to 1 axes, diagonals and areas](figures/roc.png)

The horizontal axis measures false positives among controls. The vertical axis measures true positives among participants with ADHD. The shaded area is the mean AUC. Panel D shows what happens when held-out diagnoses influence selection. Figure 1 of the original report displays a single partition at seed 0. The figure above averages all 200.

| Archived supplementary measures | Balanced accuracy | Leave-one-out accuracy | Log loss | Precision-recall AUC |
| --- | ---: | ---: | ---: | ---: |
| All correlations | 56.16% | 57.08% | 0.689 | 0.574 |
| PDE pair | 48.85% | 54.42% | 0.695 | 0.546 |
| All-label selection* | 71.59% | 73.89% | 0.528 | 0.824 |

Balanced accuracy averages sensitivity and specificity. Leave-one-out (LOO) holds out one participant at a time. The new training-only replay calculated accuracy and ROC AUC. Other measures appear only where the study reported them. In the separate coefficient association analysis, all six bootstrap percentile intervals included zero (report Table 3).

**Replay check.** Mean fold accuracies matched the archived values for all 200 repeats of the three original models. All-correlations and global-selection AUCs matched. For the PDE branch only seed 174 differed in AUC, by 0.00063146. The stored mean was 0.491256 and the new mean was 0.491252. Both round to 0.491. We have not isolated the cause of this small score discrepancy.

[Original summary](data/study_performance.csv) · [Original PDE repeats](data/study_pde_repeats.csv) · [New repeat scores and ROC data](data/nyu.json) · [Calculation details](code/README.md)

## Selection

**Question.** How much did letting the selector see the test diagnoses change the reported accuracy? Both alternatives use the same ridge ranking procedure. Training-only selection reruns it separately for each outer training set.

| Paired comparison | Selection using all labels | Selection in training folds | Accuracy decrease |
| --- | ---: | ---: | ---: |
| Original 40, supplied features | 90.00% | 65.00% | 25.00 pp |
| Original 40, Windows refit | 87.50% | 72.50% | 15.00 pp |
| NYU 226, first 10 repeats | 72.17% | 54.34% | 17.83 pp |
| NYU 226, all 200 repeats | 72.20% | 53.87% | 18.33 pp |

![Matching test splits before and after restricting feature selection to training participants, with accuracy on the left and ROC AUC on the right](figures/selection.png)

Across 200 partitions, accuracy declined by 11.01 to 26.13 percentage points. AUC declined in all 200, with a mean decrease of 0.258. A partition reuses the same cohort. These comparisons do not constitute 200 independent studies.

The original 50 fold accuracies and selected feature counts were recovered in the first ten repeats. The original fixed calibration seed yielded mean AUC 0.548 for training-only selection. The extension uses each split seed for probability calibration across all four models. The 200-repeat result is the preferred matched comparison. Group maps were still learned using all participants. Further validation should train all shared transformations within the folds.

[Original paired scores](data/study_paired_accuracy.csv) · [Training-fold checks](data/study_training_fold_checks.csv) · [Selection implementation](code/replay_nyu.py)

## Original 40

**Question.** Which reported numbers were reproduced? The original 20 ADHD and 20 control participants were assessed on the archived fixed five-fold partition. The publication reports its own AUCs in Figure 8. The new calculations use the same local scoring code for the two feature tables and pool held-out probabilities with calibration seed 0.

| Features | Published accuracy / AUC | Saved table replay | Windows refit replay |
| --- | ---: | ---: | ---: |
| All correlations | 57.50% / 0.59 | 57.50% / 0.618 | 57.50% / 0.575 |
| PDE pair | 75.00% / 0.70 | 75.00% / 0.771 | 50.00% / 0.424 |
| Training-only selection | — | 65.00% / 0.733 | 72.50% / 0.738 |
| Selection using all labels* | 90.00% / 0.94 | 90.00% / 0.913 | 87.50% / 0.873 |

The last row uses held-out labels. Six entries were chosen on the saved table and two on the Windows refit. The three published accuracies were recovered from the supplied features. The AUCs differed. Correct classification counts alone cannot identify the ranking of continuous scores. The publication's original probabilities and exact AUC aggregation would be needed to explain the gap conclusively.

| PDE starting point | Correct | Five-fold accuracy | LOO accuracy |
| --- | ---: | ---: | ---: |
| Saved coefficient table | 30/40 | 75.00% | 72.50% |
| Saved smoothed embedding | 30/40 | 75.00% | 72.50% |
| Original regional signals, embedding refitted | 21/40 | 52.50% | 50.00% |
| Regenerated regional signals, Windows | 20/40 | 50.00% | 37.50% |
| Same regenerated signals, Colab | 17/40 | 42.50% | 7.50% |

The **52.50%** run begins with the paper's regional signals. The **50.00%** run begins with newly estimated regional signals. Both are legitimate restart tests. Neither is the separate public 40-person experiment.

![Accuracy distribution across 200 split seeds for the original saved table, refit and archived NYU](figures/partitions.png)

The additional split experiment froze the PDE inputs and shuffled only the test partitions. The original saved table averaged 73.04% (62.5–77.5%). The Windows refit averaged 47.80% (27.5–65%). NYU averaged 51.94%. These means answer a different question from the single reference partition above.

[Paper, Table 4 and Figure 8](https://doi.org/10.1186/s40708-025-00283-w) · [Recalculated metrics](data/replay40.json) · [Replay script](code/replay_40.py) · [Archived scores](data/archive.json)

## Agreement

**Question.** Were the same people classified the same way? Both environments started with identical regional series and were scored under the same Windows setup and folds.

| Archive | Windows PDE | Colab PDE | Disagreements | People affected at least once |
| --- | ---: | ---: | ---: | ---: |
| Original 40, refitted signals | 50.00% | 42.50% | 19/40 (47.50%) | 19/40 |
| NYU 226 | 51.94% | 52.12% | 8,236/45,200 (18.22%) | 189/226 |

![Paired prediction counts showing gains and losses that cancel in the average](figures/agreement.png)

The NYU average gap was 0.18 percentage points on the study's fold-mean scale. On the count scale, 4,160 gains minus 4,076 losses equals 84/45,200, or 0.186 percentage points. All correlation predictions and globally selected correlation predictions matched on the fixed signals. The filtered time series matched. Sampled UMAP distance-rank correlations were 0.950 for 40 and 0.977 for NYU, yet every fitted surface changed.

**Starting earlier can change both branches.** On one AMD computer we switched the OpenBLAS computation path from Cooperlake to Haswell. With the signals fixed, 0 of 40 and 2 of 45,200 PDE decisions changed. When we restarted from images or voxels, original-40 PDE accuracy changed from 57.50% to 50.00%. In NYU, PDE accuracy changed from 51.94% to 57.99% and full connectivity from 57.12% to 58.71%. This earlier restart changed 8,582 PDE and 5,486 full connectivity decisions. The selected ICA initialization changed from 13 to 11. These names refer to software kernels, not a swap of physical processors.

[Archive comparisons](data/archive.json) · [Study methods](../../METHODS.md) · [Report sections 3.5–3.6](reading/NYU_fMRI_Reproducibility_Report.pdf)

## UMAP

**Public 40 only.** The [matched-input experiment](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51417199702) isolated the UMAP calculation by preparing the filtered input under controlled settings. Every host received identical ordered float32 values. Seed 42, one thread, 31 neighbors, Euclidean distance and minimum distance 0.1 were fixed.

![Raw and aligned maps on AMD and Intel, shared reference and a binwise difference image](figures/umap.png)

| Host | Observed processor | Native coordinate hash prefix | Aligned RMS distance to reference | Distance rank correlation to reference |
| --- | --- | --- | ---: | ---: |
| a | AMD EPYC 9V45 | `7640f949bb78` | 0.2592 | 0.99235 |
| b | AMD EPYC 7763 | `6c1ea892a941` | 0.2282 | 0.99412 |
| c | AMD EPYC 9V74 | `7640f949bb78` | 0.2592 | 0.99235 |
| d | Intel Xeon Platinum 8573C | `20d701def78e` | 0.2314 | 0.99365 |

RMS is the root mean square displacement in UMAP coordinate units after alignment. The last two columns compare each native host with the same controlled reference, not directly with another host. Hosts a and c agreed even under native settings. The other five pairs differed. All six pairs agreed under the controlled settings.

The AMD 9V45 and Intel 8573C had equal curve constants, neighbor indices and row pointers. Edge weights differed. The library dispatch also differed. This does not isolate processor hardware as the sole cause. The 306 changed bins are an image comparison after hiding cells containing fewer than three frames. No diagnosis or participant-level trajectory is displayed.

**Why graph weights matter.** A neighbor's membership depends on the distance $d$, its local offset $\rho$ and scale $\sigma$ through $\exp[-\max(0,d-\rho)/\sigma]$. The random seed fixes a sequence of sampled updates. If weights change, the same updates can move coordinates in different directions.

In a separate Numba experiment on a Xeon 8573C, changing the compilation target gave a relative graph-weight difference of $4.86\times10^{-7}$. Sampled distances changed by 5.62%, fitted surfaces by 35.87% and coefficients by 83.50% in relative norm. Thirteen of 40 predictions flipped. Supplying an identical embedding restored exact agreement downstream in that test. These percentages describe different arrays and cannot be added together.

[All four host records](data/umap-hosts.json) · [How the images were generated](code/README.md#reproduce-the-public-umap-comparison) · [Additional AMD comparison](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/tree/51b1052cb791dd334cd272e7afd5be987c6c4e37/docs/umap-comparison)

## Numerical controls

### Native jobs and seed tests

![Six CPU models grouped by observed five-fold PDE accuracy and number of hosted jobs](figures/hosts.png)

Each dot represents one processor model. The same public 40 and test folds were used in 50 Linux jobs. Twenty jobs gave 60%, fourteen gave 50% and sixteen gave 45%. All 50 gave 52.5% with all correlations and 37.5% with the public training-fold selector. Hosts were allocated unevenly. This experiment cannot rank hardware vendors.

![Three platforms compared at UMAP seeds 42, 43 and 44, with the frequency cutoff rounded up or down](figures/seeds.png)

The filtering cutoff index was either the floor or the ceiling of 0.1136 times the number of frames. Lines join discrete choices. None of the six seed and cutoff combinations made all three platforms agree. A separate fixed-curve test with ceiling cutoff and the tested fast arithmetic disabled gave 42.5% on Linux x86-64, 52.5% on Linux ARM64, 47.5% on Intel macOS, 50% on Apple silicon and 52.5% on Windows.

### Controlled reference

We pinned package versions and UMAP curve parameters, used one numerical thread, selected generic Numba compilation and Haswell OpenBLAS and restricted optional NumPy instruction paths. All 22 recorded checkpoints matched across four public 40 jobs and three public NYU jobs within each cohort in the Linux x86-64 reference test.

| Reference cohort | All correlations | Selected in training | PDE accuracy | PDE balanced accuracy | PDE LOO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public 40 | 52.50% | 37.50% | 45.00% | 45.00% | 45.00% |
| Public NYU 187 | 56.66% | 57.17% | 49.19% | 48.83% | 4.81% |

The standard [Windows and Linux validation](../../VALIDATION.md) uses its own settings. In particular, that NYU experiment uses a shuffled split. The reference here uses an unshuffled split. The public sample contains 187 eligible participants even though the menu option reads 226.

![Public accuracy with five numerical profiles, comparing five-fold and leave-one-out results within each cohort](figures/profiles.png)

| Profile | Public 40 CV / LOO | Public NYU CV / LOO | First difference from reference |
| --- | ---: | ---: | --- |
| One-thread reference | 45.00% / 45.00% | 49.19% / 4.81% | None |
| NumPy up to AVX2 | 45.00% / 45.00% | 49.19% / 4.81% | None |
| Numba Haswell | 45.00% / 0.00% | 47.55% / 49.73% | Graph weights |
| Both changes | 45.00% / 0.00% | 47.55% / 49.73% | Graph weights |
| Two BLAS threads | 55.00% / 55.00% | 49.19% / 50.80% | PCA |

Each row in this follow-up had three runs per cohort. All agreed internally. Only the AVX2-only variant also matched every reference checkpoint, with no useful speed gain. The two-thread NYU model kept its five-fold accuracy while the predictions changed.

### Testing the arithmetic directly

| Public 40 graph calculation | Linux CV / LOO | Windows CV / LOO | Same graph and labels? |
| --- | ---: | ---: | --- |
| Native | 42.5% / 0.0% | 52.5% / 57.5% | No |
| Standardize local scale | 47.5% / 0.0% | 50.0% / 10.0% | No |
| Standardize edge rounding | 47.5% / 7.5% | 47.5% / 7.5% | Yes |
| Standardize both | 50.0% / 5.0% | 50.0% / 5.0% | Yes |

This intervention used a fixed curve and ceiling cutoff. Edge rounding restored graph and prediction agreement in this test. Raw coefficients continued to differ. On a fixed mesh, exact rational derivative weights aligned the retained derivatives and design matrices. Matrix products, fitted coefficients and decision margins could still differ. All four tested mesh variants gave 19/40 in five-fold evaluation and 3/40 under LOO.

[Aggregate hardware data](data/hardware.json) · [Pinned reference program](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/275354ab13e26f6e47d205dbddf6827cc06bae7b/lab/deterministic_audit.py)

## Tuning

### Identical inputs to the classifier

![Proportion of people whose two classifier coefficients are both zero, by archived and public cohort](figures/zero-pairs.png)

When both coefficients are zero, a fixed classifier must give those people the same prediction. The public reference had 35/40 and 169/187 zero pairs. In LOO the classifier changes at each fit. On the balanced 40, leaving out one person always makes their class the training minority. This can produce extreme LOO results. The public NYU 4.81% LOO result also warrants checking the fitted margins. The balanced-sample explanation alone is insufficient there.

### Tuning on frozen features

Mean **balanced accuracy** from five outer five-fold partitions, with four-fold inner tuning on each training sample. The preprocessing remained shared. These numbers use a different metric and different splits from the main NYU table.

| Model | Refit 40 | NYU 226 |
| --- | ---: | ---: |
| PDE pair, original SVM | 46.00% | 49.01% |
| PDE pair, tuned classifier | 46.00% | 49.75% |
| Six PDE coefficients, tuned | 45.50% | 50.17% |
| Full correlations, original SVM | 63.00% | 55.08% |
| Full correlations, tuned | 56.00% | 54.34% |
| Combined features, tuned | 60.50% | 54.09% |
| Filtering and shrinkage search | 50.50% | 51.67% |

### Evaluation on new participants

A separate public experiment learned PCA and UMAP within the training folds. The PDE model classified 20/40 correctly, with sensitivity 25% and specificity 75%. LOO accuracy was 12.5%. A search over 1,000 PDE configurations produced 16 reaching 70% on the development sample and none reaching 75%.

A broader search over 5,184 connectivity configurations led to a model using Fisher-transformed shrinkage correlations, 40 features chosen by analysis of variance and ridge penalty 10. We fixed that choice before testing on 159 different NYU participants from the same public archive.

| Sample | Correct | Accuracy | ROC AUC |
| --- | ---: | ---: | ---: |
| Development, public 40 | 32/40 | 80.00% | — |
| Separate public NYU holdout | 80/159 | 50.31% | 0.473 |

On the holdout, 41/81 ADHD cases and 39/78 controls were correct. The holdout measures the generalization of this particular connectivity candidate. It does not evaluate the original PDE method. [Holdout details](data/archive.json) · [Full report, sections 3.14–3.16](reading/NYU_fMRI_Reproducibility_Report.pdf)

## Experiment records

The original report's Appendix B includes the full list of Actions runs. Artifacts can expire. Figures and retained aggregate summaries in this repository can be read without signing in.

| Question | GitHub Actions |
| --- | --- |
| Did all four public jobs complete? | [Windows and Linux](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50862311379) |
| Did the same UMAP inputs change across hosts? | [Four measured embeddings](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51417199702) |
| How much did native runs vary? | [50 jobs](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50986636992) |
| What did the CPU target and curve change? | [Numba target](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50953261614) · [Curve crossover, three of four jobs succeeded](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50982867513) |
| Which settings gave identical checkpoints? | [Linux reference](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50990195992) · [Five profiles](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50992341810) |
| Did seeds suffice? | [Seed and cutoff](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50976051117) · [Arithmetic controls](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50976463833) |
| Where did the arithmetic diverge? | [Synthetic trials](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51016924545) · [Graph replay](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51090322358) · [AMD rounding check](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51127471464) · [Fixed mesh](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51127926569) |
| How did PDE features perform with fold-local preprocessing or a different feature set? | [Training-only PCA and UMAP](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50978270274) · [Sparsity](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50980819928) · [15 specifications](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50981029778) · [1,000 configurations](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50984979846) |
| Which connectivity models were compared? | [Nested evaluation](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50978069623) · [Tangent and partial correlations](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50980777256) · [5,184 configurations](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50982470741) · [Temporal features](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51005824092) |
| Did the chosen model generalize to new participants? | [Locked NYU holdout](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50983710203) |

[Back to the walkthrough](README.md) · [Analysis scripts and data dictionary](code/README.md) · [Run the app](../../RUNNING.md)
