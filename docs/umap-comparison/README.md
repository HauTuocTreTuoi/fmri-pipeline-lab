# Same real fMRI input, different UMAP environments

This is a new, matched-input **public ADHD-200 fMRIPrep** experiment, not the archived 40-person CanICA study.

Data: 40 balanced participants selected by the existing public loader, 100 Schaefer parcels projected to 20 PCA signals, FFT filtered in the strict reference environment. Each native UMAP fit receives the exact same ordered float32 input if its SHA-256 matches. Seed 42, 31 neighbors, minimum distance 0.1, one thread; fit pooled frames then transform participants as the public 40 workflow does.

The strict arm uses the previously verified generic Numba / Haswell OpenBLAS profile with optional NumPy dispatch disabled and fixed UMAP curve constants. Native arms use normal CPU dispatch with the same public UMAP hyperparameters. GitHub-hosted CPU assignment is uncontrolled.

| Replica | Physical CPU model reported by runner | Frames | Native map hash (first 12) | Aligned RMS displacement vs strict | Distance-rank correlation vs strict |
|---|---|---:|---|---:|---:|
| a | AMD EPYC 9V45 96-Core Processor | 6683 | 7640f949bb78 | 0.2592 | 0.99235 |
| b | AMD EPYC 7763 64-Core Processor | 6683 | 6c1ea892a941 | 0.2282 | 0.99412 |
| c | AMD EPYC 9V74 80-Core Processor | 6683 | 7640f949bb78 | 0.2592 | 0.99235 |
| d | INTEL(R) XEON(R) PLATINUM 8573C | 6683 | 20d701def78e | 0.2314 | 0.99365 |

All pairwise outcomes are in [comparison.json](comparison.json). Native parameter curve values, exact input hashes, graph fingerprints, package and threadpool metadata are included.

## Matched pair

**AMD EPYC 9V45 96-Core Processor** versus **AMD EPYC 7763 64-Core Processor**. 40 people, 6,683 pooled frames per map.
Input SHA-256: \`a81d4346ea2f8c563717d3d26dcace90e171c7030490a2611ee1b1666e96d311\` (equal). Strict embedding SHA-256: \`6f9ad344542fbf41e239cb2b6fd8affb42955e9af347a05d1bfc090edcc2e625\` (equal).
Native embedding fingerprints differ. Rotation/translation-invariant rounded pair-distance fingerprints differ.

![Measured UMAP density comparison](umap_cpu_comparison.png)

The top panels show unmodified native coordinates plotted against the same axes. The bottom panels are aligned to the **same strict reference**, removing translation and rotation/reflection, but not scaling. A nonzero aligned displacement or changed sampled distance ordering indicates a difference beyond simple position/orientation. Both native panels were computed from real fMRI-derived signals, not simulations, and no points have been deliberately moved except in the bottom alignment panels.

Density images contain pooled binned counts; cells containing fewer than three frames are omitted. They reveal no subject, diagnosis, time index or per-frame coordinates. A visible difference is evidence of environment sensitivity, not proof of a CPU-only cause: libraries, compiler dispatch and arithmetic can contribute. The result is a numerical audit, not an estimate of clinical prediction accuracy.

The selected pair is the lexicographically first differing matched pair of distinct CPU models if such a pair exists; all other pairs (including agreement) are reported to avoid hiding outcomes.
