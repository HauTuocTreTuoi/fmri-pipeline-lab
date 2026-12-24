# Six-reducer fMRI experiment

The original 2-D frame embedding is the intervention boundary. The identical
label-independent FFT cutoff, XGBoost surface estimator, six-term PDE solver,
last two coefficients, RBF SVC (C=2.5, gamma=scale), and evaluation folds are
retained. All-correlations is an extra label-leakage-free classifier baseline.
The original 40 option fits UMAP shared and calls transform per participant;
the NYU option uses fit_transform jointly, matching lab/model.py.

## Conditions (pre-specified)

- **umap_native**: unchanged native UMAP coordinates (historical processing control).
- **umap**: original UMAP coordinates, globally centered, unit SD per axis, fixed sign.
- **spectral**: normalized Laplacian eigenmaps on that run's actual UMAP graph.
- **diffusion**: same graph, density normalization alpha=0.5, diffusion t=1;
  right eigenvectors. Unit-SD scaling removes the positive eigenvalue amplitude
  weights, so the difference from spectral comes from density normalization.
- **kernel_pca**: RBF kernel, gamma=1/(2 median squared landmark distance).
- **isomap**: 31-neighbor geodesic embedding.
- **pca**: full float64 SVD.

All six candidates share the same per-axis centering, scaling and deterministic
sign convention before the second FFT. Native UMAP is intentionally exempt,
because absolute coordinate scale and direction change the non-rotation-
invariant PDE fit. No rotation is optimized using diagnoses. Eigenvalues/gaps
are retained; graph disconnection is a reported failure, not silently fixed.
The dense kernel PCA and Isomap solvers are limited to 2,048 label-independent,
evenly-spaced landmark frames, then transform all others in bounded chunks.
These are landmark approximations, not exact full-cohort methods.

## Evaluation

Five-fold stratified CV; 40 uses the original runner's unshuffled option, NYU
uses 200 shuffled partitions (seed 0 through 199). Optional --repeats overrides
the number; --passes 2 repeats identical settings in one process. The script
outputs fold-mean accuracy, balanced accuracy, mean held-out fold ROC AUC,
split SD, LOO accuracy, zero-feature prevalence, timing and exact / rounded
embedding, coefficient and prediction digests. A digest is an equality
check; distinct digests alone do not quantify practical differences.
The two-pass run also reports same-host prediction agreement.
Different filtered-input fingerprints mean the cross-device comparison
includes upstream PCA, not just the dimensionality reducer.

The shared group PCA/embeddings use all subjects without labels. The results
are **transductive exploratory estimates**, not a strict new-participant
validation. Use an independent holdout or nested training-only transformations
to validate a selected method. Do not tune the method on these test labels
and report the selected maximum as an unbiased accuracy estimate.

## Run

Install the existing pinned requirements in a dedicated virtual environment.
Only aggregate results are published; no participant-level arrays are written
by the benchmark itself. Existing source preprocessing may cache private
parcel inputs. Keep .study/ and any local run exports private.

    python -m lab.reduction_benchmark --source public --cohort 40 --passes 2 --output reduction-results/40/reduction-summary.json
    python -m lab.reduction_benchmark --source public --cohort 226 --passes 2 --output reduction-results/nyu/reduction-summary.json
    python -m lab.compare_reduction reduction-results --output reduction-results/summary.md

Public mode uses the repo's established ADHD-200 derivative loader; the 226
option denotes the eligible public NYU release (previously 187). Exact
archive replication requires the verified original ROI checkpoints and
original solver, placed privately as described in RUNNING.md:

    python -m lab.reduction_benchmark --source roi --cohort 40 --passes 2 --output private-results/40/reduction-summary.json
    python -m lab.reduction_benchmark --source roi --cohort 226 --passes 2 --output private-results/226/reduction-summary.json

If original verified solver files are missing, the report explicitly identifies
the independent solver instead. For software tests only use --source demo
--cohort 40; synthetic accuracy is not ADHD evidence.

The Actions workflow schedules public 40 and public NYU independently on
Linux, Windows, macOS; Linux is repeated with identical settings in one
process. Only aggregate JSON and Markdown are uploaded. Input fingerprint,
cohort and folds must match before pooling; method and platform performance
should be considered jointly. Archived files must never be committed to
the public repository or uploaded as workflow artifacts.
