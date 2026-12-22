# One frozen NYU holdout

Decision before scores: test exactly development screen ordinal 2005 from the `20586d37610613a592a8b16d3f9729d7150d3953` grid. It was selected after the public-40 development screen, using 32/40 five-fold and 31/40 leave-one-out, not the low-regularization 40/40 leave-one-out pattern.

- Reuse Fisher-transformed Ledoit–Wolf correlation, fold-standardization operations now fit to all 40 development subjects, ANOVA k=40 and RidgeClassifier alpha=10 with class weighting and Cholesky solver. Keep the native classifier threshold unchanged.
- Development and holdout eligibility, participant IDs, labels, CIFTI paths, listed ETags and file sizes are locked to the inventory fingerprints; abort any mismatch before scoring. Train transforms, supervised feature selection and classifier using only the 40 development subjects. Do not use holdout labels until after prediction.
- The holdout includes all 159 listed eligible NYU subjects after excluding the 28 development overlaps. No further label- or result-based exclusions, alternative candidates, threshold changes or repeated scoring. Pin both original atlas blobs and reference source code.
- Primary result is correct / 159 accuracy. Report balanced accuracy, confusion counts, sensitivity, specificity and descriptive AUC. Goal: 70% minimum (at least 112 correct) and 75% ideal (at least 120 correct).
- This is subject-disjoint within one public archive, not an independent-site test, clinical validation or a reproduction of the original PDE classifier. No images, subject IDs, per-subject digests or predictions leave the runner.
