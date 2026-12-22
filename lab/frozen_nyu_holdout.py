"""Run one frozen connectivity classifier once on a subject-disjoint NYU set."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import platform
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from lab import broad_development as broad, public_data

DEV = "3d33d692a11d425716cc3dfd7e921d687bc004f2357fc6eae8faccb96c2df69d"
HOLD = "b834432b6fd72a47385a63ef792d588a7bcac95e07b1cbf122effa32a4607c28"
CODE_PINS = {
  "lab/broad_development.py": "e9d1851c522052adecac1876f5186706359c5f3a",
  "lab/public_data.py": "d5726c4b04bca097066877e96bb0e0f5b52994fc",
  "lab/tangent_connectivity.py": "62cd1d96aa29a2b6d28893a1aa7627f0ef8f8ded",
  "lab/nested_connectivity.py": "12e60b0fa4210013335c565e507c25f9f3b29544",
  "requirements.txt": "01854eae111ad9a8ae3bc3c5df822a8649ce1dd8"
}
ORDINAL = 2005
REP = "fisher_lw"
REDUCE = ("anova", 40)
MODEL = ("ridge", 10., "")


def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


def check_code_and_candidate():
    root = Path(__file__).resolve().parents[1]
    for name, expected in CODE_PINS.items():
        data = (root / name).read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if actual != expected:
            raise RuntimeError("Frozen file content changed: " + name)
    reps = [r for entries in broad.SHARDS.values() for r in entries]
    candidates_per_rep = len(broad.REDUCERS) * len(broad.MODELS)
    k, i = divmod(ORDINAL, candidates_per_rep)
    j, m = divmod(i, len(broad.MODELS))
    if (reps[k], broad.REDUCERS[j], broad.MODELS[m]) != (REP, REDUCE, MODEL):
        raise RuntimeError("Frozen candidate identity changed")


def manifests():
    dev, _ = public_data.select(40, lambda *_: None)
    baseline, _ = public_data.select(226, lambda *_: None)
    d_ids = {row[0] for row in dev}
    n_ids = {row[0] for row in baseline}
    test = [row for row in baseline if row[0] not in d_ids]
    t_ids = {row[0] for row in test}
    if (len(d_ids) != 40 or len(n_ids) != 187 or len(t_ids) != 159 or len(test) != 159 or
            len(n_ids & d_ids) != 28 or d_ids & t_ids or digest(dev) != DEV or digest(test) != HOLD):
        raise RuntimeError("Frozen subject inventory changed; no cohort substitution allowed")
    return dev, test


def fetch_parcel(row, atlas, scratch):
    """Verify the official public object's ETag and size, then use the published parcel extractor."""
    _, _, key, etag, size = row
    if not etag or not 0 < size <= 300_000_000:
        raise RuntimeError("Frozen inventory contains an invalid public object")
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                path = Path(tmp) / "bold.dtseries.nii"
                h = hashlib.sha256()
                written = 0
                with urllib.request.urlopen(public_data.object_url(key), timeout=90) as response, path.open("wb") as out:
                    header = response.headers.get("ETag", "")
                    if header.strip('"') != etag.strip('"'):
                        raise RuntimeError("Official file did not match its frozen ETag")
                    while chunk := response.read(1024 * 1024):
                        written += len(chunk)
                        if written > size:
                            raise RuntimeError("Official file exceeded frozen size")
                        h.update(chunk)
                        out.write(chunk)
                if written != size:
                    raise OSError("Incomplete official object")
                return public_data.parcel_series(path, atlas), h.hexdigest()
        except (OSError, urllib.error.URLError):
            if attempt == 2:
                raise RuntimeError("Official public CIFTI download failed after transient retries") from None
            time.sleep(2 ** attempt)
        except Exception:
            raise RuntimeError("Frozen public CIFTI file or parcel verification failed") from None
    raise RuntimeError("Unexpected acquisition state")


def extract(rows, atlas, scratch):
    with ThreadPoolExecutor(max_workers=6) as pool:
        parcels, hashes = zip(*pool.map(lambda row: fetch_parcel(row, atlas, scratch), rows))
    return parcels, digest(hashes)


def frozen_train(train_parcels, y_train):
    # Reuse the exact development representation, scaler, selector, and constructor.
    x = broad.feature_cache(train_parcels, (REP,))[0][REP]
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    select = SelectKBest(f_classif, k=REDUCE[1])
    x = select.fit_transform(x, y_train)
    return scaler, select, broad.model_new(MODEL, x).fit(x, y_train)


def frozen_predict(fitted, parcels):
    scaler, select, model = fitted
    x = broad.feature_cache(parcels, (REP,))[0][REP]
    x = select.transform(scaler.transform(x))
    return model.predict(x), model.decision_function(x)


def summarize(y, prediction, margin):
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    n = len(y)
    return {"correct": tn + tp, "n": n, "accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "specificity": tn / (tn + fp), "sensitivity": tp / (tp + fn),
            "roc_auc": float(roc_auc_score(y, margin)),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "meets_accuracy_minimum_70": tn + tp >= math.ceil(.70 * n),
            "meets_accuracy_ideal_75": tn + tp >= math.ceil(.75 * n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-cache", type=Path)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--synthetic-check", action="store_true")
    args = ap.parse_args()
    check_code_and_candidate()
    if args.synthetic_check:
        r = np.random.default_rng(2005)
        data = [r.normal(size=(34, 12)) for _ in range(48)]
        train, test = data[:40], data[40:]
        y_train = np.repeat([0, 1], 20)
        fitted = frozen_train(train, y_train)
        p, s = frozen_predict(fitted, test)
        assert p.shape == s.shape == (8,)
        assert summarize(np.tile([0, 1], 4), p, s)["n"] == 8
        print("FROZEN_HOLDOUT_SYNTHETIC_OK (no scientific score)")
        return
    if not args.private_cache or not args.summary:
        ap.error("--private-cache and --summary required")
    if args.summary.exists():
        raise RuntimeError("One-time assessment: summary already exists")
    args.private_cache.mkdir(parents=True, exist_ok=True)
    dev, test = manifests()
    y_dev = np.array([row[1] for row in dev], dtype=int)
    if np.bincount(y_dev).tolist() != [20, 20]:
        raise RuntimeError("Frozen development class counts changed")
    atlas = public_data.atlas_lookup(args.private_cache)
    print("FROZEN_INVENTORY_VERIFIED", json.dumps({"development": DEV, "holdout": HOLD,
          "n_development": len(dev), "n_holdout": len(test), "candidate": ORDINAL}), flush=True)
    bundles, dev_bytes = extract(dev, atlas, args.private_cache)
    fitted = frozen_train(bundles, y_dev)
    del bundles
    print("FROZEN_MODEL_TRAINED_ON_40", flush=True)
    holdout_bundles, holdout_bytes = extract(test, atlas, args.private_cache)
    prediction, margin = frozen_predict(fitted, holdout_bundles)
    # Labels are not an input to holdout feature construction, prediction or threshold.
    y_test = np.array([row[1] for row in test], dtype=int)
    if np.bincount(y_test).tolist() != [78, 81]:
        raise RuntimeError("Frozen holdout class counts changed")
    out = {
        "status": "one_frozen_subject_disjoint_public_NYU_holdout_same_archive",
        "development_n": len(dev), "development_manifest_fingerprint": DEV,
        "holdout_manifest_fingerprint": HOLD,
        "development_file_sha256_rollup": dev_bytes, "holdout_file_sha256_rollup": holdout_bytes,
        "subject_overlap": 0, "control_and_adhd_counts": [78, 81],
        "provenance": "Public INDI ADHD-200 fMRIPrep CIFTI. Verified listed ETags, sizes and pin-verified atlas.",
        "candidate": {"ordinal": ORDINAL, "representation": REP, "reducer": REDUCE, "model": MODEL,
                      "classifier_threshold": "unchanged sklearn predict default", "development_correct": [32, 31]},
        "code_git_blob_pins": CODE_PINS,
        "metrics": summarize(y_test, prediction, margin),
        "environment": {"python": platform.python_version(), "os": platform.platform()},
        "limitations": ["outside the 40 development subjects, not independent-site or clinical validation",
                        "candidate selected after a broad development screen; no candidates compared here",
                        "holdout is same archive NYU; scoring does not reproduce the paper's PDE features"],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(out, indent=2))
    print("FROZEN_NYU_SUMMARY", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
