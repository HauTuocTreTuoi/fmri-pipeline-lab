# Private paper correlation checkpoint gate

This standalone control scores only the **unselected 210 cached correlation features** from the allowlisted historical 40-subject archive. It never downloads or reconstructs imaging data, runs UMAP/PDE-Find, or needs original solver code. Run it only on a private computer with authorized access to the original `paper_40.npz`. The public repository contains neither this file nor the authors' verified split indices.

```sh
python -m lab.paper_correlation_gate --checkpoint /private/path/paper_40.npz --check-only
python -m lab.paper_correlation_gate --checkpoint /private/path/paper_40.npz
python -m lab.paper_correlation_gate --checkpoint /private/path/paper_40.npz --split-manifest /private/path/folds.json
```

Install the repository's pinned `requirements.txt` in the intended environment first. The default checkpoint path is the repository's existing private study-cache path if already populated. No files are written. Output is aggregate JSON (including input/split digests, environment, and confusion counts across test appearances), not per-fold or per-person labels, predictions, training indices or data. A missing file, changed digest or malformed array exits 2 and does not score. `--check-only` checks the archive, expected 40×210 matrix, 20/20 labels, scan lengths and folds without fitting.

## Private split manifest

The optional JSON object has `schema_version` (integer `1`), `checkpoint_sha256` (the verified input SHA-256 emitted by preflight) and `fivefold` (array of 1–200 repetitions). Each repetition consists of five objects with ordered, zero-based `train` and `test` arrays from the verified archive's row order (32 and 8 rows; each test fold must contain four cases and four controls). Optionally add `leave_one_out`, an array of 40 objects with ordered `train` and `test` arrays of lengths 39 and 1; otherwise conventional leave-one-out is reconstructed in archive order. Train/test sets must be disjoint and complete, and every row must be held out exactly once per repetition. Supplied train/test order is preserved. Keep the manifest private.

Without a manifest, the control uses one explicitly **reconstructed**, unshuffled stratified five-fold split and conventional leave-one-out. A valid external manifest is labeled supplied and structurally validated, not independently authenticated as the one used by the authors. Repetition totals count test appearances, not independent people.

## Scope and interpretation

The classifier pins RBF `C=1`, `gamma='scale'`, with no selection or extra scaling. The cached matrix is taken as-is: recomputing raw Pearson correlations or Nilearn's default shrinkage correlation would make a different checkpoint unless verified numerically. This control is useful ahead of PDE debugging because it has no dependency on the embedding, PDE checkpoint, or solver and uses the same archived row order. It does **not** establish the source of the archived coefficients or reproduce [journal Table 4](https://link.springer.com/article/10.1186/s40708-025-00283-w), which reports multiple split sets without publishing their exact indices. The paper's unselected results are 57.5% five-fold / 60% LOO. Do not use those values to tune the control. The public temporal and hardware experiments remain separate.

## Offline tests

```sh
python -m unittest discover -s tests -p test_paper_correlation_gate.py -v
```

Tests use an in-memory artificial 40×210 checkpoint and split manifest, not the original archive. Their synthetic score is only a fixture check.
