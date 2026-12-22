"""Locked inductive PDE test on public derivatives; never write row-level data."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

COHORT_FINGERPRINT = "3d33d692a11d425716cc3dfd7e921d687bc004f2357fc6eae8faccb96c2df69d"
PROTOCOL = "adhd40-fold-local-pde-v1"
A, B = 1.5769434601962196, 0.8950608779914887
CUTOFF, SEED, NEIGHBORS, COST = 0.1136, 42, 31, 2.5
SHARDS = 4
COUNTS = ("tn", "fp", "fn", "tp")


def score(counts):
    tn, fp, fn, tp = (counts[key] for key in COUNTS)
    n = tn + fp + fn + tp
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return dict(
        counts=counts,
        correct=tn + tp,
        total=n,
        accuracy=(tn + tp) / n,
        sensitivity=sensitivity,
        specificity=specificity,
        balanced_accuracy=(sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None,
    )


def fold_plan(y, mode):
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold

    cv = StratifiedKFold(n_splits=5, shuffle=False) if mode == "fivefold" else LeaveOneOut()
    return list(cv.split(y, y))


def fit_features(train_blocks, test_blocks, *, with_dense=False, featurizer=None):
    import numpy as np
    from sklearn.decomposition import PCA
    from umap import UMAP
    from .model import grid, independent_fit
    from .paper_replay import ceil_filter

    pca = PCA(n_components=20, svd_solver="full")
    # Preserve sklearn's training fit_transform behavior from the descriptive
    # baseline. The held-out inputs enter only below, via transform.
    flat = pca.fit_transform(np.vstack(train_blocks)).astype(np.float32)
    train = np.split(flat, np.cumsum([len(z) for z in train_blocks])[:-1])
    f_train = [ceil_filter(z, {"cutoff": CUTOFF}) for z in train]
    embedder = UMAP(n_neighbors=NEIGHBORS, min_dist=0.1, spread=1.0, a=A, b=B,
                    init="spectral", random_state=SEED, n_components=2, n_jobs=1)
    embedder.fit(np.vstack(f_train))

    def pde(z):
        coords = embedder.transform(z)
        coords = ceil_filter(coords, {"cutoff": CUTOFF})
        surface, dx = grid(coords)
        if featurizer is not None:
            return featurizer(surface, dx)
        coefficients = independent_fit(surface, dx, return_dense=with_dense)
        return coefficients if with_dense else coefficients[-2:]

    train_matrix = np.asarray([pde(z) for z in f_train])
    test_matrix = np.asarray([
        pde(ceil_filter(pca.transform(z).astype(np.float32), {"cutoff": CUTOFF}))
        for z in test_blocks
    ])
    if not (np.isfinite(train_matrix).all() and np.isfinite(test_matrix).all()):
        raise ValueError("Nonfinite solver coefficients; no score reported.")
    return train_matrix, test_matrix


def evaluate(blocks, y, folds):
    import numpy as np
    from sklearn.metrics import confusion_matrix
    from sklearn.svm import SVC

    cm = np.zeros((2, 2), dtype=int)
    covered = set()
    degenerate_test_count = 0
    for number, (train, test) in enumerate(folds, 1):
        if set(train) & set(test) or set(test) & covered:
            raise RuntimeError("Non-disjoint evaluation split.")
        covered.update(test)
        train_x, test_x = fit_features([blocks[i] for i in train], [blocks[i] for i in test])
        p = SVC(C=COST, kernel="rbf", gamma="scale").fit(train_x, y[train]).predict(test_x)
        cm += confusion_matrix(y[test], p, labels=[0, 1])
        degenerate_test_count += int(np.all(test_x == 0, axis=1).sum())
        print(f"Completed evaluation fold {number}/{len(folds)}", flush=True)
    return dict(zip(COUNTS, map(int, cm.ravel()))), degenerate_test_count


def run(args):
    import platform
    import numpy as np
    from . import config
    from .public_data import public_parcels

    if (args.mode == "fivefold" and args.shard != 0) or not 0 <= args.shard < SHARDS:
        raise ValueError("Invalid shard for the locked split.")
    config.DATA = args.private_dir
    config.DATA.mkdir(parents=True, exist_ok=True)
    blocks, y, provenance = public_parcels(40, lambda *_: None)
    if len(blocks) != 40 or y.shape != (40,) or np.bincount(y, minlength=2).tolist() != [20, 20]:
        raise RuntimeError("Unexpected cohort shape or labels.")
    if provenance["dataset_fingerprint"] != COHORT_FINGERPRINT:
        raise RuntimeError("Public cohort fingerprint changed; no score produced.")
    folds = fold_plan(y, args.mode)
    if args.mode == "loo":
        folds = folds[args.shard::SHARDS]
    counts, degenerates = evaluate(blocks, y, folds)
    result = dict(
        protocol=PROTOCOL, mode=args.mode, shard=args.shard, folds=len(folds),
        counts=counts, zero_pair_count=degenerates,
        cohort=provenance["dataset_fingerprint"], parcels=provenance["raw_parcels_sha256"],
        environment={"cpu": os.environ.get("AUDIT_CPU", "unknown"), "python": platform.python_version()},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


def merge(args):
    files = [json.loads(p.read_text()) for p in sorted(args.input.rglob("*.json"))]
    expected = {("fivefold", 0), *(("loo", i) for i in range(SHARDS))}
    keys = {(row["mode"], row["shard"]) for row in files}
    if keys != expected or len(files) != len(expected):
        raise RuntimeError("A required aggregate shard is missing or duplicated.")
    if {row["cohort"] for row in files} != {COHORT_FINGERPRINT} or len({row["parcels"] for row in files}) != 1:
        raise RuntimeError("Cohort or standardized parcel bytes differ between shards.")
    if {row["protocol"] for row in files} != {PROTOCOL}:
        raise RuntimeError("Mixed evaluation protocols.")
    output = {"protocol": PROTOCOL, "cohort": COHORT_FINGERPRINT,
              "parcels": files[0]["parcels"],
              "environments": sorted({tuple(sorted(row["environment"].items())) for row in files})}
    for mode in ("fivefold", "loo"):
        pick = [row for row in files if row["mode"] == mode]
        expected_folds = 5 if mode == "fivefold" else 10
        expected_total = 40 if mode == "fivefold" else 10
        if any(row["folds"] != expected_folds or sum(row["counts"].values()) != expected_total for row in pick):
            raise RuntimeError("A shard did not evaluate the expected fold count.")
        counts = {k: sum(row["counts"][k] for row in pick) for k in COUNTS}
        result = score(counts)
        if result["total"] != 40 or counts["tn"] + counts["fp"] != 20 or counts["fn"] + counts["tp"] != 20:
            raise RuntimeError("Final totals do not represent the full balanced cohort.")
        output[mode] = result | {"zero_pair_count": sum(row["zero_pair_count"] for row in pick)}
    output["both_at_least_70_percent"] = all(output[mode]["correct"] >= 28 for mode in ("fivefold", "loo"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("LOCKED_PDE_RESULT", json.dumps(output), flush=True)


def smoke():
    import numpy as np
    from .model import synthetic

    blocks, y = synthetic()
    # This checks the same fit/project/solve/classify path, offline. The
    # scientific scores are always generated separately from the fixed cohort.
    indices = np.arange(6)
    counts, degenerates = evaluate(blocks[:6], y[:6], [(indices[:4], indices[4:])])
    assert sum(counts.values()) == 2 and degenerates <= 2
    for mode in ("fivefold", "loo"):
        plan = fold_plan(y, mode)
        assert sorted(i for _, te in plan for i in te) == list(range(len(y)))
    print("Offline PDE fold fixture passed.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("run")
    fit.add_argument("--mode", choices=["fivefold", "loo"], required=True)
    fit.add_argument("--shard", type=int, required=True)
    fit.add_argument("--private-dir", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    combine = sub.add_parser("merge")
    combine.add_argument("--input", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    sub.add_parser("smoke")
    args = p.parse_args()
    if args.command == "smoke":
        smoke()
    elif args.command == "merge":
        merge(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
