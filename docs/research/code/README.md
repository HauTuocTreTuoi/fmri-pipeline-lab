# Reproduce the analysis

[Walkthrough](../README.md) · [Numerical results](../RESULTS.md) · [Aggregate inputs](../data/) · [Runner guide](../../../RUNNING.md)

## Build the companion without any participant records

From the repository root, use Python 3.12 in an isolated environment. These versions describe the analysis replay. Keep the [app installation](../../../RUNNING.md) separate because its numerical stack is different.

```bash
python -m pip install -r docs/research/code/requirements.txt
python docs/research/code/verify.py
python docs/research/code/figures.py
python docs/research/code/companion.py
```

The first script checks the aggregate results. The next two regenerate the statistical [figures](../figures/) and [companion PDF](../reading/Research_companion.pdf) in place. The two measured UMAP images are already included. Their optional rebuild uses the original public host reports as described below. The figures use a white background, grayscale shading and labelled axes. All plotted values come from the aggregate records below.

## Repeat classification with the authorized archive

The archived classifiers require the matching private `fMRI_Pipeline_Lab.zip`. Keep it outside the repository. The scripts read the named feature tables in memory after checking their SHA-256 values. They never export rows of predictions, coordinates or labels. Treat working files as private during analysis.

```bash
python docs/research/code/replay_40.py /path/to/fMRI_Pipeline_Lab.zip
python docs/research/code/replay_nyu.py /path/to/fMRI_Pipeline_Lab.zip ../nyu-replay --workers 4 --repeats 200
```

Use an unused output directory. The NYU calculation is CPU intensive. For a smoke test, use `--repeats 1` in a separate directory. Compare the printed 40-person results to [replay40.json](../data/replay40.json) and the full replay's `nyu.json` to [nyu.json](../data/nyu.json). Repeat-level probability scores can differ slightly across numerical builds. A replay begins at frozen features. It cannot assess how stable a fresh image analysis will be.

**Two selectors are present.** The analysis scripts reproduce the archive's ridge elimination procedure. Within each outer training fold, each inner leave-one-out sample gets its own elimination path. Choose the subset size with the highest inner accuracy, breaking ties in favor of the smaller size. Refit the ranking on the outer training subjects and apply those columns to the held-out subjects. The app's [faster selector](../../../lab/evaluate.py) estimates leave-one-out performance along a common path. The historical whole-cohort branch is included solely to measure the effect of using test labels.

**Scoring.** Each outer model is an unscaled radial-basis support vector classifier with C = 2.5, gamma set to scale, and probabilities enabled. Class 1 denotes ADHD. Accuracy uses predicted classes. AUC uses the positive-class probability returned on each held-out fold. The classifier's class predictions can differ from thresholding its calibrated probabilities at 0.5. Report both metrics on their own scales.

- Original 40. One fixed, stratified five-fold partition and calibration seed 0. The raw PDE columns are 2 and 4, using zero-based indices.
- NYU 226. Five stratified folds shuffled at seeds 0 through 199. Use each seed for calibration in all four branches. PDE columns are 4 and 5 in this archive. The original ten-repeat sensitivity analysis used calibration seed 0 throughout. Its AUCs are retained separately in the JSON.
- Each repeat contributes one held-out prediction per participant. Compute AUC once per repeat on all held-out probabilities and average these areas. For each integer number of false positives from 0 to 103, retain the bottom and top of the ROC step. Linearly interpolate between consecutive score thresholds when there are ties. This preserves the area when curves are averaged. [verify.py](verify.py) checks the area under every displayed mean curve against the mean of the 200 AUCs.
- The study's accuracy is the unweighted mean across five folds, then across repeats. Pooling the counts weights the one 46-person fold slightly more than the four 45-person folds. Both are given in the [results](../RESULTS.md). The middle 95% across split seeds describes sensitivity to the partition. It gives no population confidence interval.

## Reproduce the public UMAP comparison

The [four-host experiment](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51417199702) uses public fMRIPrep derivatives. Its [exact source](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/c5a82bd3ded7b0747d795a296b2e68bbae9f0247/lab/umap_visualization.py) and [workflow](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/c5a82bd3ded7b0747d795a296b2e68bbae9f0247/.github/workflows/umap-visualization.yml) are pinned to the producing revision. The [original branch gallery](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/tree/51b1052cb791dd334cd272e7afd5be987c6c4e37/docs/umap-comparison) includes a second AMD comparison. Future GitHub-hosted jobs can receive different processors.

[UMAP host records](../data/umap-hosts.json) contain the machine reports, fingerprints and all six pairwise outcomes. To redraw the two UMAP images, download the public job artifacts `umap-host-a` and `umap-host-d` from the linked run if they are still available. Extract them locally as `a/report.json` and `d/report.json` beneath a single folder outside this repository. Run `python docs/research/code/figures.py --reports /path/to/that-folder`. The script checks the original host fingerprints before using the aggregated bins. GitHub may expire artifacts. The rendered figures remain available in this repository.

The displays use pooled counts from hosts a and d and their common reference. Bins below three frames are suppressed to zero. Rows index the first coordinate, columns the second. The plots transpose them for standard Cartesian display and show all occupied bins. Alignment translates and rotates or reflects each native map to its own identical reference without scaling it. The difference panel is the absolute difference of the two displayed grids. No individual trajectories can be read from the plots.

## Sources for the other figures

| File | Contents |
| --- | --- |
| [nyu.json](../data/nyu.json) | Each score row contains mean fold accuracy as a fraction, number correct out of 226 and ROC AUC. Each mean ROC row contains the lower and upper true-positive rates at that false-positive count. |
| [replay40.json](../data/replay40.json) | Accuracy, correct count, ROC AUC and feature counts for the reference and refitted feature tables. |
| [archive.json](../data/archive.json) | Earlier paired runs and restart tests from the reproducibility kit, frozen-feature split study and the public connectivity holdout. Accuracy fields are fractions. |
| [hardware.json](../data/hardware.json) | Aggregate 50-job audit, seed and cutoff trials, graph interventions and three-replica numerical profiles. Accuracy fields are percentages. |
| [Archived summary](../data/study_performance.csv), [10 paired comparisons](../data/study_paired_accuracy.csv), [50 fold checks](../data/study_training_fold_checks.csv) and [200 stored PDE repeats](../data/study_pde_repeats.csv) | Original study tables used for verification. |
| [public40-linux.json](../data/public40-linux.json) | Completed public Linux job from [run 50862311379](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/50862311379). |
| [Study report](../reading/NYU_fMRI_Reproducibility_Report.pdf) | Section 3 and Appendices A–B describe the original comparisons, tuning, numerical controls and run identifiers. |

For the independent Linux reference calculation use [the pinned launcher](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/275354ab13e26f6e47d205dbddf6827cc06bae7b/lab/deterministic_audit.py) in a separate checkout. Follow Appendix A of the report. The regular [hosted workflow](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/workflows/run-pipeline.yml) runs the public app with its own defaults. The 226 option selects the public NYU release when the source is public. Inspect the actual number of participants in every summary.

