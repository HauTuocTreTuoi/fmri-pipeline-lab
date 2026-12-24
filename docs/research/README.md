# fMRI Pipeline Reproducibility

[Project home](../../README.md) · [Slides](reading/ADHD_fMRI_Two_Archives.pdf) · [PowerPoint with speaker notes](reading/ADHD_fMRI_Two_Archives.pptx) · [Figure guide](reading/Research_companion.pdf) · [Full report](reading/NYU_fMRI_Reproducibility_Report.pdf) · [Results](RESULTS.md)

**The key experiment was to move the starting point upstream.** The classifier reproduced the published accuracy when we supplied the saved coefficients. When we asked the pipeline to learn those coefficients again from brain signals, nine fewer people were classified correctly. We then tested how much the result depended on the computer, the test groups and the use of labels during feature selection.

### Follow the six-slide presentation

| Slide | Topic | Companion |
| --- | --- | --- |
| 1 | [Cohorts](#cohorts), [method](#how-a-scan-becomes-a-prediction) and [original replication](#restarting-the-original-study) | Page 1 |
| 2 | [NYU classification results and ROC curves](#accuracy-and-roc-auc) | Pages 1–2 |
| 3 | [Feature selection](#why-the-72-estimate-changed) and [split sensitivity](#robustness-and-next-steps) | Page 3 |
| 4 | [UMAP](#the-umap-comparison), [cross-platform agreement](#agreement-between-computers) and [hosted tests](RESULTS.md#numerical-controls) | Pages 4–5 |
| 5 | [Numerical controls and seed sensitivity](RESULTS.md#numerical-controls) | Page 6 |
| 6 | [Feature limitations, tuning and next experiment](#robustness-and-next-steps) | Page 7 |

The six-slide deck, **fMRI Pipeline Reproducibility**, covers all seven pages of the 23 December illustrated companion, using its ten figures (with simplified hosted-run and zero-pair charts), with the context from the 22 December report. Speaker notes are included on every slide. The extended report and companion are unchanged; their references to the earlier slide numbering refer to the [archived 21-slide PowerPoint](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/36bd50cca72bb976336f486484417414efee7ab1/docs/research/reading/ADHD_fMRI_Two_Archives.pptx) and [PDF](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/36bd50cca72bb976336f486484417414efee7ab1/docs/research/reading/ADHD_fMRI_Two_Archives.pdf). No installation is needed to read the figures.

## Cohorts

**Slide 1 · Report Table 1.** Each participant contributes one resting scan and one diagnostic label. A frame is one time point in the scan. The model makes a prediction for a person after using the frames to construct features.

| Experiment | People | ADHD / controls | Frames | How we obtained 20 signals |
| --- | ---: | ---: | ---: | --- |
| Original study | 40 | 20 / 20 | 7,104 | Group independent components from preprocessed scans |
| Archived NYU extension | 226 | 123 / 103 | 39,735 | Group independent components after study-specific preprocessing |
| Public 40 | 40 | 20 / 20 | 6,683 | Group principal components from 100 cortical parcels |
| Public NYU | 187 | 96 / 91 | 32,912 | Same public procedure using eligible NYU scans |

Eight people overlap between the original study and the NYU extension. Nineteen of the original study participants also appear in the public 40. These samples answer different questions and should be reported separately.

### How a scan becomes a prediction

**Slide 1 · Report sections 2.3–2.5.** For each person the input is a table with time down the rows and 20 brain signals across the columns. We compared two ways of summarizing that table.

| | Correlation features | PDE coefficients |
| --- | --- | --- |
| What is measured? | How strongly signals vary together over the scan. | How a fitted surface changes with frame number and a learned coordinate. |
| How is it built? | Compute a 20 × 20 matrix. Keep its lower triangle, including 190 distinct pairs and 20 diagonal entries. | Filter the time series. Fit a shared UMAP embedding. Fit an XGBoost surface per participant and estimate a sparse partial differential equation (PDE). |
| What reaches the classifier? | All 210 entries, or a selected subset. | Two weights on curvature terms, $u_{xx}$ and $u u_{xx}$. |
| What predicts the class? | A radial-basis support vector machine (SVM). | The same type of SVM on the same test folds. |

## The UMAP comparison

**Slide 4 · Companion page 4.** Uniform Manifold Approximation and Projection (UMAP) places frames with similar signal patterns near one another. The two axes have no anatomical units. Within one run the frames share a fitted map. Neither axis denotes a participant or a diagnosis.

![Six measured density maps showing native CPU outputs, the strict reference, aligned CPU outputs and their absolute difference](figures/umap.png)

**How to read the image**

1. **A and B** show the native AMD and Intel outputs. Both received the same ordered 6,683 × 20 input matrix from the public 40, with seed 42, 31 neighbors, minimum distance 0.1 and one thread.
2. **C** shows the map obtained with controlled numerical settings. All four hosts returned exactly the same coordinates in this condition.
3. **D and E** align each native map to C. Translation, rotation and reflection are allowed. Scale is preserved. Both axes use the same units and limits across panels.
4. **F** subtracts the displayed counts and takes the absolute value. The darkest bin differs by 14 frames. Of 336 bins occupied in either aligned display, 306 differ. Bins with fewer than three frames are suppressed. This counts bins, not participants.

The shapes remain broadly similar. The measured distances between sampled pairs of frames also changed, so changing orientation alone cannot explain the result. AMD and Intel found the same neighbors in this comparison. The first observed UMAP difference was the strength of the links between them. [Inspect the four-host comparison](RESULTS.md#umap) or [open the full-size figure](figures/umap.png).

### Why a small geometric change can matter

**Slides 1, 4 and 6 · Extended background.** Let $x$ be the first UMAP coordinate and $u$ the second. For each participant, XGBoost estimates $u(x,t)$ using the frame number $t$. The PDE fit estimates two coefficients that multiply $u_{xx}$ and $u u_{xx}$.

If the horizontal axis alone is stretched to $x'=2x$, the same surface has $u_{x'x'}=u_{xx}/4$. Its curvature coefficients would need to be four times larger to express the same contributions. This is an illustration of the units in the equation. We did not measure a twofold stretch in these maps. A uniform change in scale can also be absorbed by some classifiers. Nonuniform changes, refitting and thresholding can affect people differently.

## Restarting the original study

**Slide 1 · Report Table 4.** We held the 40 people and their five test groups fixed. The top three rows show the effect of changing the saved input. The bottom two rows begin a separate comparison with the same refitted regional signals supplied to both systems.

![Restarting after the saved map gave 30 of 40 correct, compared with 21 of 40 from the original signals, 20 on Windows and 17 on Colab with refitted signals](figures/restart.png)

The dashed line marks 50% on this balanced sample. Each correct decision moves accuracy by 2.5 percentage points. Starting from the saved map recovered all 40 coefficient pairs used by the classifier. Starting from the original signals reproduced the filtered arrays, then diverged at the embedding. [See the paper's accuracy and AUC alongside the two checkpoint replays](RESULTS.md#original-40).

## Agreement between computers

**Slide 4 · Report Table 5.** The systems extracted features independently. We then scored both sets on one system with identical folds. A small difference in mean accuracy can hide changes in opposite directions.

![Counts of paired PDE outcomes on Windows and Colab for the original 40 and archived NYU 226](figures/agreement.png)

- **Original 40.** The PDE model changed its prediction for 19 people. Windows alone was right for 11, Colab alone for eight.
- **NYU 226.** Windows and Colab averaged 51.94% and 52.12%. Colab gained 4,160 correct predictions and lost 4,076. That leaves 84 more correct decisions but **8,236 changed decisions out of 45,200**. At least one decision changed for 189 of the 226 participants.
- **Connectivity.** When we held the regional signals fixed, both connectivity classifiers kept their predicted labels. When we restarted from the images, changing the numerical library could also change the regional signals and connectivity predictions.

The [hardware experiments](RESULTS.md#numerical-controls) separate several possible causes. The paired environments alone cannot identify a CPU-only effect.

## Accuracy and ROC AUC

**Slide 2 · Report Table 2, updated comparison.** All four NYU rows below use the same 200 shuffled, stratified five-fold partitions. Each person appears once as a test case per partition.

| NYU 226 | Accuracy | Mean ROC AUC | Correct / 45,200 |
| --- | ---: | ---: | ---: |
| All correlations | 57.12% | 0.555 | 25,817 |
| Two PDE coefficients | 51.94% | 0.491 | 23,476 |
| Selection within training folds | 53.87% | 0.545 | 24,349 |
| Selection using all labels, biased comparison | 72.20% | 0.804 | 32,634 |

**Accuracy** counts correct labels at the classifier's decision rule. Predicting ADHD for everybody would be right for 123/226 people, or 54.42%. **ROC AUC** asks how often a participant with ADHD ranks above a control, counting ties as half. A score with no ranking information has AUC 0.5.

![Mean ROC curves for full correlations, PDE coefficients, training-only selection and global label selection. Three curves lie near the diagonal.](figures/roc.png)

Read each graph from left to right as the threshold becomes more permissive. The horizontal axis is the fraction of controls incorrectly classified as ADHD. The vertical axis is the fraction of ADHD participants correctly identified. The diagonal is chance ranking. The highlighted area under each mean curve equals the mean AUC across repetitions. [Full-size ROC curves](figures/roc.png) · [Exact values and checks](RESULTS.md#nyu-226)

### Why the 72% estimate changed

**Slide 3 · Report section 3.2.** Selecting 39 entries once with all 226 labels gave the model information about the people it would later predict. To measure the effect, we repeated selection separately within each training fold.

![Each gray line pairs one split with and without test-label access. The mean falls from 72.20% to 53.87% for accuracy and 0.804 to 0.545 for ROC AUC.](figures/selection.png)

Each light line joins the same partition under the two selection rules. The black line joins the means. Accuracy fell by **18.33 percentage points**, and AUC fell by **0.258**. Both fell in every one of the 200 partitions. The earlier 10-repeat check gave 54.34% and AUC 0.548 under training-only selection. The new experiment uses more partitions of the same participants.

## Robustness and next steps

**Slides 3, 5 and 6 · Report sections 3.3, 3.10 and 3.16.** With the two PDE features fixed, changing test groups yielded the following distributions.

![Box plots of PDE accuracy over 200 shuffled five-fold partitions for the original saved and refit tables and the archived NYU sample](figures/partitions.png)

The boxes cover the middle half of the scores. The middle bar is the median, the whiskers show the range and the text gives the mean. The refit reached at most 65%. Rearranging the folds never recovered the original 75%.

The controlled Linux profile made all 22 measured checkpoints repeatable within each tested public cohort. Its five-fold PDE accuracy was 45.00% on the public 40 and 49.19% on public NYU 187. Fixing the arithmetic answered a reproducibility question. Predictive performance still needs a separate test.

**The next study should reserve participants before learning any shared representation.** Fit the maps, embedding, selection and classifier tuning on training data only. Lock the numerical profile and thresholds before evaluating the reserved sample. Compare individual decisions across systems as well as accuracy and AUC.

[All experiments and numerical controls](RESULTS.md) · [Redraw the graphs](code/README.md) · [Run the public app or replay private checkpoints](../../RUNNING.md) · [Back to the project](../../README.md)

