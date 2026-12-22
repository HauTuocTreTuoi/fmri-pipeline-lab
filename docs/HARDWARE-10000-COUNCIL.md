# Synthetic UMAP CPU/OS portability sweep

This time-gated diagnostic runs 2,500 distinct deterministic synthetic fixtures on each of four ordinary GitHub runners, for **10,000 matched executions**, not 10,000 scans or independent observations. No subject data or scoring enters the workflow. It is separate from development and holdout classification and does not reproduce the paper.

Five strata, 500 each: near the local radius boundary, ordinary exponential arguments, subnormal/underflow arguments, integer-anchored near-tied neighbor distances, and asymmetric membership weights including zero local scale. Fixture input anchor: `ac2582bdb8f9ac82d2b2712a8f0388f0bf667cbad530f2b426cc19d4ea8ac7d4`. Identical Python and numerical package versions, generic Numba and one numerical thread reduce software variability; platform-specific binary builds and math libraries still differ. Actual runner CPU and library information are recorded. The comparison is of CPU/OS environments, not CPU-only effects.

Three separate comparison arms:

1. Euclidean distance and ordering on the integer-generated coordinates, with exact squared-distance ordering and point-index tie-break. This arm does not drive the graph's frozen fixture inputs.
2. UMAP local calibration on a fixed sorted distance table (one fixture at a time), and subsequent directed weights.
3. The original compiled UMAP membership function and a strict fastmath-off compilation of that same function, both run on fixed distances, index order, and local scales/radii. Compare against an explicit binary32 rounding reference using high-precision Decimal exponentiation and verify selected cases at higher precision. Construct and compare the graph union separately. Within-run repeatability is checked on 50 representative inputs.

Aggregation fails on missing hosts, duplicate/missing fixtures, changed settings/anchors, or differing reference output. Report exact matches, absolute and ULP differences, zeros/underflow, neighbor changes, and strict-vs-native comparisons by family. Identical reference values demonstrate portability of a reference weighting implementation only; they do not establish the exact real-data primitive, a production fix, or improved accuracy.
