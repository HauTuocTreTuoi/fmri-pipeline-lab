"""Locked, paired PDE coefficient ablation on the already examined public cohort."""
import argparse
import json
import os
from pathlib import Path
import platform

from .pde_fold_local import COHORT_FINGERPRINT, COST, COUNTS, fit_features, fold_plan, score

PROTOCOL = "adhd40-pde-sparsity-15case-ablation-v1"
# source selects sparse [0] or dense ridge [1]. Width two means the
# u_xx and u*u_xx coefficients. Scaling is fit only on outer training data.
FEATURES = {
    "sparse_pair_raw": (0, 2, False),
    "sparse_pair_standardized": (0, 2, True),
    "dense_ridge_pair_raw": (1, 2, False),
    "dense_ridge_pair_standardized": (1, 2, True),
    "dense_ridge_six_standardized": (1, 6, True),
}

CLASSIFIERS = {
    "rbf_c2p5": ("rbf", COST),
    "rbf_c0p25": ("rbf", 0.25),
    "linear_c1": ("linear", 1.0),
}
VARIANTS = {
    f"{feature}__{classifier}": (*spec, *settings)
    for feature, spec in FEATURES.items()
    for classifier, settings in CLASSIFIERS.items()
}


def evaluate(blocks, y, folds, mode):
    import numpy as np
    from sklearn.metrics import confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    matrices = {label: np.zeros((2, 2), dtype=int) for label in VARIANTS}
    zero_vectors = dict.fromkeys(VARIANTS, 0)
    seen = set()
    for i, (train, test) in enumerate(folds, 1):
        if set(train) & set(test) or set(test) & seen:
            raise RuntimeError("Non-disjoint evaluation split.")
        seen.update(test)
        a, b = fit_features([blocks[k] for k in train], [blocks[k] for k in test], with_dense=True)
        if a.shape != (len(train), 2, 6) or b.shape != (len(test), 2, 6):
            raise RuntimeError("Unexpected sparse/dense coefficient array dimensions.")
        for label, (source, width, standardize, kernel, cost) in VARIANTS.items():
            tr, te = a[:, source, -width:], b[:, source, -width:]
            model = SVC(C=cost, kernel=kernel, gamma="scale")
            if standardize:
                model = make_pipeline(StandardScaler(), model)
            prediction = model.fit(tr, y[train]).predict(te)
            matrices[label] += confusion_matrix(y[test], prediction, labels=[0, 1])
            zero_vectors[label] += int(np.all(te == 0, axis=1).sum())
        print(f"ABLATION_PROGRESS {mode} {i}/{len(folds)}", flush=True)
    if len(seen) != len(y) and mode != "synthetic":
        raise RuntimeError("A validation prediction is missing.")
    return {
        k: score(dict(zip(COUNTS, map(int, cm.ravel())))) | {
            "zero_feature_vector_count_before_classifier_scaling": zero_vectors[k]
        }
        for k, cm in matrices.items()
    }


def smoke():
    import numpy as np
    from .model import synthetic, independent_fit

    z = np.linspace(0, 1, 80)
    surface = np.sin(2 * z[:, None] + 3 * z) + np.cos(4 * z[:, None] - z)
    old = independent_fit(surface, 0.04)
    sparse, dense = independent_fit(surface, 0.04, return_dense=True)
    assert np.array_equal(old, sparse)
    assert dense.shape == (6,) and np.isfinite(dense).all() and np.any(dense != 0)
    blocks, y = synthetic()
    out = evaluate(blocks[:6], y[:6], [(np.arange(4), np.arange(4, 6))], "synthetic")
    assert len(VARIANTS) == 15 and set(out) == set(VARIANTS) and all(row["total"] == 2 for row in out.values())
    print("Offline sparse/dense shared-path fixture passed.", flush=True)


def run(args):
    import numpy as np
    from . import config
    from .public_data import public_parcels

    config.DATA = args.private_dir
    config.DATA.mkdir(parents=True, exist_ok=True)
    blocks, y, manifest = public_parcels(40, lambda *_: None)
    if len(blocks) != 40 or y.shape != (40,) or np.bincount(y, minlength=2).tolist() != [20, 20]:
        raise RuntimeError("Unexpected cohort shape or labels.")
    if manifest["dataset_fingerprint"] != COHORT_FINGERPRINT:
        raise RuntimeError("Public cohort fingerprint changed; no score produced.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    header = {
        "protocol": PROTOCOL,
        "evaluation_status": "exploratory repeated reuse of the same public cohort, not an external validation",
        "cohort": manifest["dataset_fingerprint"], "parcels": manifest["raw_parcels_sha256"],
        "environment": {"cpu": os.environ.get("AUDIT_CPU", "unknown"), "python": platform.python_version(),
                        "platform": platform.platform()},
        "settings": {"seed": 42, "fft": "ceil", "fit": "PCA20 then UMAP on outer train only", "solver": "independent",
                     "dense_l1_column_normalized_ridge_lambda": 1e-5, "classifiers": CLASSIFIERS,
                     "paired_feature_sets": FEATURES},
    }
    out = dict(header)
    for mode in ("fivefold", "loo"):
        metrics = evaluate(blocks, y, fold_plan(y, mode), mode)
        if any(row["total"] != 40 for row in metrics.values()):
            raise RuntimeError("A complete evaluation must produce 40 predictions per profile.")
        out[mode] = metrics
        (args.output_dir / f"{mode}.json").write_text(json.dumps(header | {mode: metrics}, indent=2) + "\n")
        print("PDE_ABLATION_15_PART", json.dumps({"mode": mode, "metrics": metrics}), flush=True)
    out["both_at_least_70_percent_descriptive_only"] = {
        k: all(out[mode][k]["correct"] >= 28 for mode in ("fivefold", "loo"))
        for k in VARIANTS
    }
    (args.output_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PDE_ABLATION_15_RESULT", json.dumps(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke")
    live = sub.add_parser("run")
    live.add_argument("--private-dir", type=Path, required=True)
    live.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    smoke() if args.command == "smoke" else run(args)


if __name__ == "__main__":
    main()
