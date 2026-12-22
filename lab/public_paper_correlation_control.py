"""Unselected correlation control on the known reconstructed public ADHD-40."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
from nilearn.connectome import ConnectivityMeasure, sym_matrix_to_vec
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from . import config, public_data
from .paper_correlation_gate import typed_hash

EXPECTED_COHORT = "3d33d692a11d425716cc3dfd7e921d687bc004f2357fc6eae8faccb96c2df69d"
EXPECTED_FIVEFOLD = "599f47e23a730a03a3ffa327363fca7ef04c8f344b9b8727bc1cbd26939c3709"
EXPECTED_PAIR = "3941b13446458ea3b19375f50fc2702da43aeac48416fd4eb424d6344f844f26"
CLASSES = [20, 20]


def split_hash(folds):
    encoded = json.dumps([(tr.tolist(), te.tolist()) for tr, te in folds], separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def splits(y):
    if len(y) != 40 or np.bincount(y).tolist() != CLASSES:
        raise ValueError("expected 20 cases and 20 controls")
    rng = np.random.default_rng(202612220200)
    neg = rng.permutation(np.flatnonzero(y == 0))
    pos = rng.permutation(np.flatnonzero(y == 1))
    whole = np.arange(len(y))
    pair = []
    for i, j in zip(neg, pos):
        test = np.sort(np.array([i, j]))
        train = np.setdiff1d(whole, test, assume_unique=True)
        assert np.bincount(y[train]).tolist() == [19, 19]
        pair.append((train, test))
    output = {
        "fivefold": list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)),
        "literal_loo": list(LeaveOneOut().split(y, y)),
        "balanced_pair_diagnostic": pair,
    }
    for folds in output.values():
        assert sorted(np.concatenate([te for _, te in folds]).tolist()) == whole.tolist()
        assert all(not np.intersect1d(tr, te).size for tr, te in folds)
    return output


def feature_bank(blocks):
    """Cross only estimator and treatment of the constant diagonal."""
    if len(blocks) != 40 or any(b.ndim != 2 or b.shape[1] != 20 or
                                len(b) < 30 or not np.isfinite(b).all() for b in blocks):
        raise ValueError("expected 40 finite 20-channel time series")
    pearson = np.stack([np.corrcoef(np.asarray(b, dtype=np.float64), rowvar=False) for b in blocks])
    shrinkage = ConnectivityMeasure(kind="correlation", vectorize=False).fit_transform(blocks)
    legacy = ConnectivityMeasure(kind="correlation", vectorize=True).fit_transform(blocks)
    out = {}
    lower = np.tril_indices(20)
    for name, values in (("pearson", pearson), ("nilearn_ledoit_wolf", shrinkage)):
        m = values[:, lower[0], lower[1]]
        s = sym_matrix_to_vec(values)
        if m.shape != (40, 210) or not np.isfinite(m).all() or not np.isfinite(s).all():
            raise RuntimeError("unexpected nonfinite or 210-feature shape")
        if not (np.allclose(m[:, lower[0] == lower[1]], 1., rtol=0, atol=2e-7) and
                np.allclose(s[:, lower[0] == lower[1]], 1 / np.sqrt(2), rtol=0, atol=2e-7)):
            raise RuntimeError("unexpected correlation diagonal")
        out[name + "_unit_diagonal"] = m
        out[name + "_sqrt2_scaled_diagonal"] = s
    if not np.array_equal(out["nilearn_ledoit_wolf_sqrt2_scaled_diagonal"], legacy):
        raise RuntimeError("Nilearn arm does not exactly match repository vectorization")
    return out


def evaluate(x, y, folds):
    pred = np.full(40, -1, dtype=int)
    gammas = []
    for tr, te in folds:
        clf = SVC(C=1.0, gamma="scale", kernel="rbf").fit(x[tr], y[tr])
        pred[te] = clf.predict(x[te])
        gammas.append(float(clf._gamma))
    if (pred < 0).any():
        raise RuntimeError("missing predictions")
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {"correct": tp + tn, "count": len(y), "accuracy_percent": 2.5 * (tp + tn),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensitivity_percent": 5.0 * tp, "specificity_percent": 5.0 * tn,
            "effective_gamma": {"min": min(gammas), "median": float(np.median(gammas)),
                                "max": max(gammas)}}


def score(blocks, y, locking=True):
    foldsets = splits(y)
    digests = {k: split_hash(f) for k, f in foldsets.items()}
    if locking and (digests["fivefold"] != EXPECTED_FIVEFOLD or
                    digests["balanced_pair_diagnostic"] != EXPECTED_PAIR):
        raise RuntimeError("preceding fivefold or balanced-pair split identity changed")
    if importlib.metadata.version("nilearn") != "0.10.4":
        raise RuntimeError("requires pinned Nilearn 0.10.4 vectorization")
    controls = feature_bank(blocks)
    arms = {}
    for name, x in controls.items():
        one = {k: evaluate(x, y, f) for k, f in foldsets.items()}
        two = {k: evaluate(x, y, f) for k, f in foldsets.items()}
        if one != two:
            raise RuntimeError("repeat did not reproduce summary")
        arms[name] = {"estimates": one, "vector_fingerprint": typed_hash(x),
                      "same_process_repeat_aggregate_match": True}
    no_signal = {k: evaluate(np.zeros((40, 210)), y, f) for k, f in foldsets.items()}
    return {"arms": arms, "no_signal_reference": no_signal, "split_fingerprints": digests,
            "roi_proxy_fingerprint": typed_hash(np.vstack(blocks)),
            "length_sequence_fingerprint": typed_hash(np.asarray([len(b) for b in blocks], dtype=np.int64))}


def smoke():
    rng = np.random.default_rng(143)
    y = np.tile(np.arange(2), 20)
    blocks = [rng.normal(size=(50 + (i % 6), 20)).astype(np.float32) for i in range(40)]
    result = score(blocks, y, locking=False)
    if len(result["arms"]) != 4 or any(
            arm["estimates"]["fivefold"]["count"] != 40 for arm in result["arms"].values()):
        raise RuntimeError("synthetic check incomplete")
    refs = result["no_signal_reference"]
    if [refs[k]["correct"] for k in ("fivefold", "literal_loo", "balanced_pair_diagnostic")] != [20, 0, 20]:
        raise RuntimeError("no-signal control exposed an unexpected validation change")
    print("CORRELATION_SELF_TEST_OK", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--aggregate", type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.self_test:
            smoke()
            return
        if args.aggregate is None:
            p.error("--aggregate required")
        scratch = os.environ.get("RUNNER_TEMP")
        with tempfile.TemporaryDirectory(prefix="fmri-public-correlation-private-", dir=scratch) as d:
            config.DATA = Path(d)
            try:
                blocks, y, manifest = public_data.public_regions(40, lambda *_: None)
            except Exception as exc:
                # Private jobs never expose individual URLs/identifiers in diagnostics.
                raise SystemExit(f"Public input loading failed: {type(exc).__name__}") from None
            if manifest["dataset_fingerprint"] != EXPECTED_COHORT or manifest["nilearn_id_overlap"] != 19:
                raise RuntimeError("locked reconstructed cohort identity changed")
            result = score(blocks, y)
            report = {
                "scope": "approximate_public_unselected_correlation_control_not_paper_replication",
                "primary_approximation": "pearson_unit_diagonal",
                "paper_unselected_correlation_published_reference_percent": {"fivefold": 57.5, "literal_loo": 60.},
                "source": manifest["source"],
                "preprocessing": manifest["method"],
                "cohort_fingerprint": manifest["dataset_fingerprint"],
                "nilearn_overlap": manifest["nilearn_id_overlap"],
                "class_counts": np.bincount(y).tolist(),
                "proxy": "20 shared group-PCA components of 100 Schaefer parcels, not 20 CanICA regions",
                "fit_scope": "shared unsupervised PCA across the 40 before evaluation; not inductive",
                "features": 210,
                "classifier": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "selection": False,
                               "feature_scaling": False, "class_weight": None},
                "validation": {"fivefold_seed": 42, "balanced_pair_seed": 202612220200,
                               "paper_exact_folds_available": False},
                "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                "libraries": {p: importlib.metadata.version(p) for p in
                                              ("nilearn", "numpy", "scipy", "scikit-learn", "nibabel")}},
                **result,
            }
            args.aggregate.parent.mkdir(parents=True, exist_ok=True)
            args.aggregate.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print("PUBLIC_CORRELATION_SUMMARY " + json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
