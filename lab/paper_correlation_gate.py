"""Private connectivity-only control for the verified historical ADHD-40 checkpoint."""
import argparse
import hashlib
import io
import json
import platform
import sys
import zipfile
from pathlib import Path

from . import config

N = 40
P = 210
MODE = "unselected_checkpoint_correlations"
MAX_MANIFEST_BYTES = 2_000_000


class InvalidInput(ValueError):
    """An input that cannot be used for this control."""


def bounded_read(path, cap, name):
    try:
        with path.open("rb") as stream:
            blob = stream.read(cap + 1)
    except OSError:
        raise InvalidInput(name + "_missing_or_unreadable") from None
    if len(blob) > cap:
        raise InvalidInput(name + "_too_large")
    return blob


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def typed_hash(a):
    import numpy as np

    a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
    prefix = json.dumps([a.dtype.str, list(a.shape)], separators=(",", ":")).encode()
    return sha(prefix + b"\0" + a.tobytes())


def checkpoint(path):
    import numpy as np

    raw = bounded_read(path, 10_000_000, "checkpoint")
    digest = sha(raw)
    if digest != config.HASHES["paper_40.npz"]:
        raise InvalidInput("checkpoint_checksum_mismatch")
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            x, y, lengths = (z[key] for key in ("cbc", "y", "lengths"))
    except (KeyError, ValueError, TypeError, OSError, EOFError, zipfile.BadZipFile):
        raise InvalidInput("checkpoint_missing_or_malformed_arrays") from None
    if x.shape != (N, P) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise InvalidInput("checkpoint_expected_40_by_210_finite_correlations")
    if y.shape not in {(N,), (N, 1), (1, N)} or y.dtype.kind not in "biuf":
        raise InvalidInput("checkpoint_invalid_label_vector")
    y = y.reshape(N)
    if not np.isin(y, [0, 1]).all() or int((y == 1).sum()) != 20:
        raise InvalidInput("checkpoint_expected_20_labels_per_class")
    if lengths.shape not in {(N,), (N, 1), (1, N)} or lengths.dtype.kind not in "iuf":
        raise InvalidInput("checkpoint_invalid_scan_lengths")
    lengths = lengths.reshape(N)
    if not (np.isfinite(lengths).all() and (lengths > 0).all()
            and np.equal(lengths, np.floor(lengths)).all()):
        raise InvalidInput("checkpoint_invalid_scan_lengths")
    # The allowlisted archive SHA binds row identity/order even without IDs.
    # Include typed hashes to make any discrepancy in actual array inputs visible.
    y = y.astype(np.int64)
    fingerprints = {"checkpoint_sha256": digest, "correlations_sha256": typed_hash(x),
                    "labels_sha256": typed_hash(y), "lengths_sha256": typed_hash(lengths),
                    "row_identity": "ordered_rows_of_allowlisted_checkpoint"}
    return x, y, fingerprints


def require_keys(mapping, required, optional=()):
    if (not isinstance(mapping, dict) or not set(required) <= mapping.keys()
            or mapping.keys() - set(required) - set(optional)):
        raise InvalidInput("manifest_schema_error")


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidInput("manifest_duplicate_key")
        result[key] = value
    return result


def validate_indices(values, count):
    if (not isinstance(values, list) or len(values) != count
            or any(type(i) is not int or not 0 <= i < N for i in values)
            or len(set(values)) != count):
        raise InvalidInput("manifest_invalid_or_duplicate_row_index")
    return values


def validate_partition(folds, count, held_out, y):
    if not isinstance(folds, list) or len(folds) != count:
        raise InvalidInput("manifest_wrong_fold_count")
    covered = []
    out = []
    for fold in folds:
        require_keys(fold, ("train", "test"))
        train = validate_indices(fold["train"], N - held_out)
        test = validate_indices(fold["test"], held_out)
        if set(train).intersection(test):
            raise InvalidInput("manifest_train_test_overlap")
        if held_out == 8 and int(y[test].sum()) != 4:
            raise InvalidInput("manifest_wrong_fivefold_class_balance")
        covered.extend(test)
        out.append({"train": train, "test": test})
    if sorted(covered) != list(range(N)):
        raise InvalidInput("manifest_test_coverage_not_once_per_repeat")
    return out


def fold_dicts(splits):
    return [{"train": tr.tolist(), "test": te.tolist()} for tr, te in splits]


def build_splits(y, fingerprint, path=None):
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold

    if path is None:
        five = [fold_dicts(StratifiedKFold(n_splits=5, shuffle=False).split(y, y))]
        loo = fold_dicts(LeaveOneOut().split(y, y))
        source = {"fivefold": "reconstructed_fixed_unshuffled",
                  "leave_one_out": "reconstructed_exhaustive",
                  "matches_published_split_manifest": False}
    else:
        try:
            manifest = json.loads(bounded_read(path, MAX_MANIFEST_BYTES, "manifest"),
                                  object_pairs_hook=no_duplicate_keys)
        except (ValueError, UnicodeError, RecursionError) as exc:
            if isinstance(exc, InvalidInput):
                raise
            raise InvalidInput("manifest_invalid_json") from None
        require_keys(manifest, ("schema_version", "checkpoint_sha256", "fivefold"),
                     ("leave_one_out",))
        if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
            raise InvalidInput("manifest_schema_error")
        if manifest["checkpoint_sha256"] != fingerprint["checkpoint_sha256"]:
            raise InvalidInput("manifest_checkpoint_row_identity_mismatch")
        if not isinstance(manifest["fivefold"], list) or not 1 <= len(manifest["fivefold"]) <= 200:
            raise InvalidInput("manifest_expected_one_to_200_fivefold_repeats")
        five = manifest["fivefold"]
        loo = manifest["leave_one_out"] if "leave_one_out" in manifest else (
            fold_dicts(LeaveOneOut().split(y, y)))
        source = {"fivefold": "externally_supplied_validated_indices",
                  "leave_one_out": ("externally_supplied_validated_indices"
                                    if "leave_one_out" in manifest else "reconstructed_exhaustive"),
                  "matches_published_split_manifest": "not_independently_authenticated"}
    five = [validate_partition(r, 5, 8, y) for r in five]
    loo = validate_partition(loo, N, 1, y)
    encoded = json.dumps({"fivefold": five, "loo": loo}, sort_keys=True, separators=(",", ":"))
    return five, loo, {**source, "ordered_split_sha256": sha(encoded.encode()),
                       "fivefold_repeats": len(five), "leave_one_out_folds": N}


def evaluate_partition(x, y, folds):
    import numpy as np
    from sklearn.metrics import confusion_matrix
    from sklearn.svm import SVC

    pred = np.full(N, -1, dtype=np.int64)
    for fold in folds:
        tr, te = fold["train"], fold["test"]
        # Unchanged direct SVC defaults except for explicitly pinning the paper's
        # documented RBF and the standard default C/gamma for clarity.
        pred[te] = SVC(kernel="rbf", C=1.0, gamma="scale").fit(x[tr], y[tr]).predict(x[te])
    if (pred < 0).any():
        raise RuntimeError("incomplete validated partition")
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def summarize(parts):
    sums = {k: sum(p[k] for p in parts) for k in ("tn", "fp", "fn", "tp")}
    tn, fp, fn, tp = (sums[k] for k in ("tn", "fp", "fn", "tp"))
    total = sum(sums.values())
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return {"confusion_counts": sums, "test_appearances": total,
            "accuracy": (tp + tn) / total, "sensitivity": sens, "specificity": spec,
            "balanced_accuracy": (sens + spec) / 2}


def audit(path, manifest=None, check_only=False):
    import numpy as np
    import sklearn
    import scipy
    from threadpoolctl import threadpool_limits

    x, y, fp = checkpoint(path)
    five, loo, splits = build_splits(y, fp, manifest)
    result = {"status": "validated_no_fit" if check_only else "complete",
              "mode": MODE, "scope": "standalone_cached_feature_control_not_paper_replication",
              "dimensions": {"subjects": N, "correlation_features": P},
              "classifier": {"kernel": "rbf", "C": 1.0, "gamma": "scale",
                             "scaling": "none", "class_weight": None, "feature_selection": False},
              "fingerprints": fp, "validation": splits,
              "environment": {"python": platform.python_version(), "system": platform.system(),
                              "machine": platform.machine(), "sklearn": sklearn.__version__,
                              "numpy": np.__version__, "scipy": scipy.__version__,
                              "fit_threadpool_limit": 1}}
    if not check_only:
        with threadpool_limits(limits=1):
            result["metrics"] = {
                "fivefold": summarize([evaluate_partition(x, y, r) for r in five]),
                "leave_one_out": summarize([evaluate_partition(x, y, loo)]),
            }
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=config.DATA/"data"/"paper_40.npz")
    p.add_argument("--split-manifest", type=Path)
    p.add_argument("--check-only", action="store_true", help="Validate files and folds without training")
    args = p.parse_args(argv)
    try:
        result = audit(args.checkpoint, args.split_manifest, args.check_only)
    except InvalidInput as exc:
        print(json.dumps({"status": "blocked_invalid_input", "mode": MODE, "code": str(exc)}))
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
