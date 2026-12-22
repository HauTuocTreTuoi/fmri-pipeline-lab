# Matched Windows/Linux public ADHD-40 graph replay

This four-arm diagnostic is not a production change. It starts from the public reference arm of run 50976463833 (same data manifest, ceiling FFT rule, seed 42, exact decimal curve pinned by IEEE-754 bits, cohort order, classifier, folds, independent PDE solver and per-fit thread controls). Both hosts reconstruct those same public inputs independently, use no original study files, and keep arrays in their own ephemeral job. Do not interpret the comparison as a causal CPU effect. Source or intermediate artifacts with participant rows, paths, values, coordinates and predictions are not published.

| Arm | Local calibration | Membership weights |
|---|---|---|
| native_graph | UMAP default | UMAP default |
| calibration_only | Strict evaluation of the same calibration loop, constants and float32 accumulators, with rounded exponential | UMAP default |
| edge_only | UMAP default | Rounded exponential after float32 subtraction and division |
| both | Strict calibration | Rounded membership |

No change to distance metric, neighbor selection, graph union, graph pruning, layout or update order, random-state initialization, XGBoost, PDE fit, SVC, or label handling. Calibration uses the same UMAP loop, tolerance, floor, row order and constants; its strict floating-point evaluation can move a bisection decision. Its fixed log2(31) constant is limited to these settings. Rounded exp uses float64 exp before a single float32 conversion, with a high-precision Decimal fallback near float32 rounding midpoints. Interpret as a diagnostic candidate, not a proof of correct rounding for all possible inputs.

The gate requires matched filtered inputs, cohort identity, label/order fingerprints and folds before cross-platform effect attribution. For a candidate to pass, the training CSR graph, transform directed graphs, fivefold and leave-one-out prediction digests must match and same-host full replays must repeat. Same-host repeats reuse the precursor inputs but rebuild the UMAP and downstream estimator objects. If native already agrees, the design cannot demonstrate a fix for that pair. If only graph bytes match, first divergence and downstream traces remain informative but do not establish a full fix. Additional Windows/Linux-host and original creator environment evidence would be required before adopting this path. Synthetic or reconstructed performance is never substituted for exact replication of the paper.

Only aggregate hashes, overall and per-class metrics, version/CPU metadata and diagnostics are published. No targeted score or threshold informs selection among arithmetic candidates. The separate temporal screen used balanced-pair validation; here literal leave-one-out is retained only to compare the original repo reference procedure, not to assert out-of-site accuracy.
