# Reading the experiments

[Research walkthrough](docs/research/README.md) · [Results and ROC AUC](docs/research/RESULTS.md) · [Reproducing the figures](docs/research/code/README.md) · [Using the app](RUNNING.md)

The **Overview** and the first part of **Compare** display fixed aggregate measurements from the earlier project. The **Results** explorer and the local run comparison use new outputs from the computer running the app. The two sources are intentionally distinct. No participant-level records are embedded in the dashboard.

## What changed across environments?

The starting regional signals were fixed. For 40 subjects, the study used one stratified five-fold partition. For NYU it averaged 200 shuffled stratified five-fold runs. The leave-one-out figures come from a separate evaluation.

| Cohort | Model | Windows | Google Colab | Colab minus Windows |
| --- | --- | ---: | ---: | ---: |
| 40 | All connections | 57.50% | 57.50% | 0.00 pp |
| 40 | Globally selected connections | 87.50% | 87.50% | 0.00 pp |
| 40 | PDE | 50.00% | 42.50% | −7.50 pp |
| 40 | PDE leave-one-out | 37.50% | 7.50% | −30.00 pp |
| NYU | All connections | 57.12% | 57.12% | 0.00 pp |
| NYU | Globally selected connections | 72.20% | 72.20% | 0.00 pp |
| NYU | PDE | 51.94% | 52.12% | +0.18 pp |
| NYU | PDE leave-one-out | 54.42% | 47.35% | −7.08 pp |

Differences use unrounded scores and are expressed in percentage points (pp). The global selection rows are optimistic because the selection procedure had access to held-out labels.

- **40 subjects.** The PDE predictions disagreed for 19 of 40 participants. Windows alone was correct for 11 and Colab alone for eight.
- **NYU.** The PDE predictions disagreed in 8,236 of 45,200 paired test appearances. Windows alone was correct in 4,076 and Colab alone in 4,160. These counts largely cancel at the aggregate level. There were 189 unique participants with at least one changed prediction. The repeated appearances are dependent observations.
- **First observed divergence.** The filtered regional signals matched. UMAP distances had high rank correlation, about 0.950 and 0.977 respectively, but the coordinates differed. Every fitted surface and PDE coefficient row changed in each cohort. An exact numerical difference alone says little about its practical size.
- **Checkpoint evidence.** Using the 40-subject paper coefficients or keeping its embedding fixed yielded 75% five-fold accuracy. Refitting from the paper signals yielded 52.5%. This points to sensitivity upstream of the final SVM.
- **Hardware evidence.** A separate local BLAS comparison used Cooperlake and Haswell computation paths. Starting earlier in the pipeline changed PDE accuracy from 57.5% to 50% for 40 subjects and 51.94% to 57.99% for NYU. This shows sensitivity to numerical implementation. The cross-environment observations cannot isolate the CPU from the OS, library builds, thread scheduling, and other differences.

## How the public runner works

The 40-scan mode downloads the [Nilearn ADHD-200 subset](https://nilearn.github.io/stable/modules/description/adhd.html) and estimates 20 CanICA maps. Other modes begin at a verified study checkpoint or explicitly generated demo signals.

1. **Connectivity.** Nilearn computes a correlation matrix and vectorizes the lower triangle including the scaled diagonal, yielding 210 entries. The explorer restores the diagonal when plotting the matrix.
2. **Embedding.** Frequency filtering is applied per participant. The cutoff index is the sequence length times the configured cutoff, rounded down for 40 subjects and up for NYU. UMAP uses two dimensions. The smaller cohort is projected by participant after fitting the shared model. The NYU joint embedding is split by sequence lengths. Both coordinates are then filtered again.
3. **Surface.** XGBoost predicts coordinate two from coordinate one and frame number. Evaluating a grid gives a fitted surface. The displayed 32 × 32 grid is a sampled view. The x axis of the mathematical model denotes an embedding coordinate, not a physical brain location.
4. **PDE.** The six columns in the local export are 1, u, uₓ, u·uₓ, uₓₓ and u·uₓₓ. The default SVM uses the final two. Saved input arrays are reordered into this convention. Reusing paper or Windows coefficients bypasses fitting.
5. **Solver provenance.** Without the original verified modules, the independent solver uses local polynomial derivatives, discards edge bands, ranks terms using ridge regression, and selects a sparse refit on held-out grid points. It is a separate estimator from [PDE-FIND](https://github.com/snagcliffs/PDE-FIND). The optional study path uses the original local 40-subject routines or the NYU system builder and STRidge. The surrounding runner, model selection and package versions can still differ from the earlier study.
6. **Validation.** Each model sees the same outer splits. Accuracy is the mean of the fold accuracies, then averaged across repeats. Balanced accuracy is calculated from all out-of-fold predictions in a repeat. A confusion matrix shows raw counts for one repeat, so its pooled accuracy may differ slightly from the unweighted mean when fold sizes differ.

The optional connectivity selector follows a ridge elimination path, using the leave-one-out smoother identity to score each subset along that path. The default runs this procedure inside each outer training fold. **Global** fits once on the whole cohort and is retained only for historical comparison. The earlier validation check found 87.5% versus 72.5% on one 40-subject partition and 72.17% versus 54.34% in ten paired NYU splits. Those are separate historical experiments. The [200-repeat extension](docs/research/RESULTS.md#nyu-226) repeats the original leave-one-out ranking procedure inside each training fold and saves mean ROC curves. The app's faster common-path selector can give different subsets. Even with training-fold selection, group CanICA and UMAP can use the full cohort. A strictly inductive estimate requires learning all shared transformations on training subjects only.

## Repeating an experiment

Start from the same checkpoint and use identical settings on each computer. Keep the input files in the same participant order. Record the Git commit as well as the report. Compare the input checksums, environment information and selected columns before comparing accuracy. For machine comparisons, keep individual exports within the authorized research environment.

- `report.json` records settings, solver path, versions, thread pools, checkpoint checksums when present, participant labels, coefficients and model predictions.
- `predictions.csv` has one row per participant per repeat, using one-based row indices. Labels are 0 for control and 1 for ADHD.
- `coefficients.csv` has one row per participant in canonical order.
- `output.npz` contains the feature arrays, embeddings and sequence lengths. It uses the public runner’s output format and is not a drop-in replacement for the original study checkpoint.
- `views/` and `run.log` stay in the run folder and are excluded from the export ZIP.

## Background

- Bica et al. (2025), [Learning image derived PDE-phenotypes from fMRI data](https://doi.org/10.1186/s40708-025-00283-w).
- [ADHD-200 Preprocessed Connectomes Project](https://preprocessed-connectomes-project.org/adhd200/download.html).
- [PDE-FIND reference implementation](https://github.com/snagcliffs/PDE-FIND).

The published paper provides methodological background. The Windows and Colab comparison above is from the separate project runs.


## Public fMRIPrep experiments (online and local)

The public source directly downloads ADHD-200 preprocessed CIFTI derivatives and phenotype CSVs from the INDI public S3 bucket. The legacy NITRC Nilearn archives returned an HTML anti-bot page to hosted runners, so the public experiment uses an independently documented source. It never substitutes records into a historical checkpoint.

- **40 option.** Balanced 20 control and 20 ADHD records, prioritizing eligible original Nilearn IDs and filling remaining places in sorted ID order. The source manifest reports how many of the original IDs were available.
- **NYU option.** All labeled NYU records in the public training-release phenotype CSV with at least one available resting CIFTI run passing its available quality flag. The original NYU benchmark used 226 subjects; the actual public count is reported separately.
- **Signal extraction.** For each participant the first eligible published CIFTI resting run is parcellated on the fsaverage5 cortical mesh (10,242 vertices per hemisphere) using the Schaefer 100-parcel 7-network atlas. Vertex correspondence is matched by hemisphere and vertex number. Parcel means are detrended and standardized, then a group PCA projects all subject time points into 20 components. This is a different dimensionality reduction from the original voxel-level CanICA. No claim of matching original PDE features is made.
- **Downstream.** The public experiment uses the existing FFT, UMAP, independent XGBoost/sparse derivative fit and SVM validation. Group PCA and UMAP are transductive. Global selection additionally accesses held-out labels; use training-fold selection for exploratory evaluation.
- **Provenance.** The source manifest includes the atlas annotation Git blob hashes, selected object fingerprint, overlap count and actual cohort size. The raw CIFTI data are downloaded one object at a time, with only private parcel caches retained. Aggregate-only outputs are shared from GitHub Actions; private report exports are available from local or Colab runs.

Data source: [INDI ADHD-200](https://fcon_1000.projects.nitrc.org/indi/adhd200/), [preprocessed repository](https://preprocessed-connectomes-project.org/adhd200/), [Schaefer atlas](https://github.com/ThomasYeoLab/CBIG/tree/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal). Cite the contributing consortium, preprocessing pipeline (fMRIPrep), and Schaefer et al. (2018) for the atlas. See the upstream dataset terms before use.
