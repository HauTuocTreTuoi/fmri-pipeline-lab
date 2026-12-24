# Public six-reducer benchmark — 24 December 2026

Source: [GitHub Actions run 51631450476](https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/actions/runs/51631450476), commit `085a4e72f22a61b733e0f05bf8b3e1a03b153b9c`. Four hosted real-data jobs completed (Linux and Windows, both cohorts); macOS jobs were cancelled before execution. The procedure is documented in [REDUCTION_BENCHMARK.md](../../REDUCTION_BENCHMARK.md).

The public cohorts are not the original archived samples. All methods share the same participant order, labels and outer folds within each cohort; shared unsupervised preprocessing uses the entire cohort, so these are exploratory transductive results. All six candidate embeddings use common centering, sign orientation and per-axis unit SD. The native UMAP control does not. Kernel PCA and Isomap use 2,048 landmarks. Spectral and diffusion methods reuse the run-specific UMAP graph. No test-label parameter tuning was performed.

## Public 40 (n=40, 20 ADHD, 6,683 frames)

Stratified five-fold CV × 1 repeat(s). Majority-class pooled baseline: 50.00%. All-210-correlation mean fold accuracy: Linux 52.50%, Windows 52.50%.

| Method | Linux accuracy | Windows accuracy | Absolute gap (pp) | Linux / Windows mean fold AUC | Identical five-fold predictions? | Identical LOO predictions? | Zero PDE pairs (L / W) |
|---|---:|---:|---:|---:|---|---|---:|
| Native UMAP (control) | 60.00% | 52.50% | 7.5000 | 0.581 / 0.581 | No | No | 82.50% / 87.50% |
| Normalized UMAP | 47.50% | 55.00% | 7.5000 | 0.512 / 0.575 | No | No | 87.50% / 92.50% |
| Laplacian Eigenmaps | 47.50% | 47.50% | 0.0000 | 0.450 / 0.450 | Yes | Yes | 75.00% / 75.00% |
| Diffusion Maps | 55.00% | 55.00% | 0.0000 | 0.650 / 0.650 | Yes | Yes | 80.00% / 80.00% |
| RBF Kernel PCA (landmarks) | 52.50% | 52.50% | 0.0000 | 0.588 / 0.588 | Yes | Yes | 70.00% / 70.00% |
| Isomap (landmarks) | 60.00% | 60.00% | 0.0000 | 0.575 / 0.575 | Yes | Yes | 72.50% / 72.50% |
| PCA (full SVD) | 47.50% | 47.50% | 0.0000 | 0.562 / 0.562 | Yes | Yes | 80.00% / 80.00% |

Two repeated Linux passes have exact embedding, PDE and prediction hashes for every condition. Across Linux and Windows the participant/dataset, label/order and split hashes match; the filtered-signal and graph hashes differ, even after the recorded rounding. No method has identical embedding or PDE hashes across these operating systems. Prediction digest equality is exact; inequality does not quantify the flip count. Thus this is end-to-end reproducibility, not a reducer-isolated test on byte-identical cross-OS inputs.

## Public NYU (n=187, 96 ADHD, 32,912 frames)

Stratified five-fold CV × 200 repeat(s). Majority-class pooled baseline: 51.34%. All-210-correlation mean fold accuracy: Linux 56.21%, Windows 56.21%.

| Method | Linux accuracy | Windows accuracy | Absolute gap (pp) | Linux / Windows mean fold AUC | Identical five-fold predictions? | Identical LOO predictions? | Zero PDE pairs (L / W) |
|---|---:|---:|---:|---:|---|---|---:|
| Native UMAP (control) | 52.05% | 49.70% | 2.3515 | 0.504 / 0.482 | No | No | 90.37% / 90.91% |
| Normalized UMAP | 48.77% | 46.56% | 2.2075 | 0.486 / 0.448 | No | No | 86.63% / 86.63% |
| Laplacian Eigenmaps | 48.46% | 48.45% | 0.0161 | 0.482 / 0.482 | No | Yes | 66.31% / 66.31% |
| Diffusion Maps | 49.73% | 49.73% | 0.0000 | 0.477 / 0.477 | Yes | Yes | 67.91% / 67.91% |
| RBF Kernel PCA (landmarks) | 53.09% | 53.08% | 0.0053 | 0.539 / 0.539 | No | Yes | 77.01% / 77.01% |
| Isomap (landmarks) | 49.09% | 49.09% | 0.0001 | 0.489 / 0.489 | No | Yes | 85.56% / 85.56% |
| PCA (full SVD) | 47.48% | 47.48% | 0.0026 | 0.443 / 0.443 | No | Yes | 83.42% / 83.42% |

Two repeated Linux passes have exact embedding, PDE and prediction hashes for every condition. Across Linux and Windows the participant/dataset, label/order and split hashes match; the filtered-signal and graph hashes differ, even after the recorded rounding. No method has identical embedding or PDE hashes across these operating systems. Prediction digest equality is exact; inequality does not quantify the flip count. Thus this is end-to-end reproducibility, not a reducer-isolated test on byte-identical cross-OS inputs.

## Independent local verification

Two additional local Linux passes on the public 40 matched the hosted Linux filtered-input hash, graph hash, and every embedding, PDE and prediction digest across all seven conditions. This is a byte-identical-input verification between two execution environments, independent of the Windows comparison. [Local aggregate evidence](data/reduction-benchmark-local-40.json). An optional local NYU rerun reached the same filtered-input and fold digests as hosted Linux, but was stopped before model completion after both hosted NYU jobs succeeded; it is not counted as a completed rerun.

## Interpretation

- Isomap leads the six normalized methods on public 40 (60.00% on both operating systems), whereas Kernel PCA leads on NYU (53.09% Linux, 53.08% Windows). Diffusion Maps gives the highest public-40 mean fold AUC (0.650) and identical five-fold decisions on both cohorts across operating systems.
- Spectral, Kernel PCA, Isomap and PCA have nearly equal NYU accuracy across operating systems, but their prediction digests differ; exact per-appearance agreement fractions cannot be recovered from aggregate digests.
- Kernel PCA does not exceed the all-correlation baseline on NYU. A large fraction of PDE coefficient pairs remain zero across methods. Better classification stability may partly reflect weak or degenerate features.
- The best reported public accuracy is 60%; there is no evidence that any variant reproduces the original publication’s 75% accuracy. The 40- and NYU-public cohorts can overlap, so they are not independent external validation sets. A new-participant holdout with training-only shared transformations is required before claiming generalization.
- Exact archived 40 and 226 evaluation requires the original verified ROI checkpoints and, for matching the historical solver, the reviewed original solver files. Do not release participant-level files publicly.

Aggregate source: [reduction-benchmark-public.json](data/reduction-benchmark-public.json).
