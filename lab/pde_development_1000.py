"""Frozen 1,000-case PDE development grid on the previously reused public cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from .model import independent_library
from .pde_fold_local import COHORT_FINGERPRINT, fit_features, fold_plan

PROTOCOL = "adhd40-pde-development-1000-v1"
LAMBDAS = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
FEATURES = {
    "dense_pair": (0, 2),
    "dense_six": (0, 6),
    "thresholded_pair": (1, 2),
    "thresholded_six": (1, 6),
}
COSTS = (.03, .1, .3, 1.0, 4.0)
CLASSIFIERS = {
    "rbf_raw_unweighted": ("rbf", False, None),
    "rbf_scaled_unweighted": ("rbf", True, None),
    "rbf_scaled_balanced": ("rbf", True, "balanced"),
    "linear_squared_hinge_scaled_unweighted": ("linear_squared_hinge", True, None),
    "logistic_l2_scaled_unweighted": ("logit", True, None),
}
CASES = tuple(product(LAMBDAS, FEATURES, COSTS, CLASSIFIERS))
INDEX_LAMBDA = {value: j for j, value in enumerate(LAMBDAS)}
THRESHOLD = 0.1


def bank(surface, dx):
    # Same signed library and fixed 90/10 within-subject split as the current
    # solver. Compute the derivatives and sufficient statistics only once.
    a, y, train, _ = independent_library(surface, dx)
    raw = a[train]
    scale = np.maximum(np.linalg.norm(raw, ord=1, axis=0), 1e-14)
    normalized = a / scale
    x = normalized[train]
    gram, rhs = x.T @ x, x.T @ y[train]
    out = np.empty((len(LAMBDAS), 2, 6), dtype=float)
    for i, lam in enumerate(LAMBDAS):
        effect = np.linalg.solve(gram + lam*np.eye(6), rhs)
        dense = effect / scale
        # With each library column normalized to equal L1 scale, coefficients
        # on that normalized scale are comparable within this subject. Apply
        # the fixed relative effect cutoff before undoing column normalization.
        keep = np.abs(effect) >= THRESHOLD * np.max(np.abs(effect))
        out[i, 0], out[i, 1] = dense, np.where(keep, dense, 0.)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite ridge coefficients.")
    return out


def classifier(name, cost):
    family, scaled, weights = CLASSIFIERS[name]
    if family == "logit":
        estimator = LogisticRegression(C=cost, penalty="l2", solver="liblinear",
                                       class_weight=weights, random_state=0, max_iter=5000)
    elif family == "linear_squared_hinge":
        estimator = LinearSVC(C=cost, loss="squared_hinge", dual=False, class_weight=weights,
                              random_state=0, max_iter=5000)
    else:
        estimator = SVC(C=cost, kernel=family, gamma="scale", class_weight=weights)
    return make_pipeline(StandardScaler(), estimator) if scaled else estimator


def split_digest(folds):
    meta = [(tr.tolist(), te.tolist()) for tr, te in folds]
    return hashlib.sha256(json.dumps(meta, separators=(",", ":")).encode()).hexdigest()


def evaluate(blocks, y, folds, mode):
    estimates = np.full((len(CASES), len(y)), -1, dtype=np.int8)
    test_zero = np.zeros(len(CASES), dtype=int)
    const_train_folds = np.zeros(len(CASES), dtype=int)
    observed = set()
    for i, (train, test) in enumerate(folds, 1):
        if set(train) & set(test) or set(test) & observed:
            raise RuntimeError("Non-disjoint development folds.")
        observed.update(test)
        a, b = fit_features([blocks[k] for k in train], [blocks[k] for k in test], featurizer=bank)
        if a.shape != (len(train), len(LAMBDAS), 2, 6) or b.shape != (len(test), len(LAMBDAS), 2, 6):
            raise RuntimeError("Unexpected coefficient bank dimensions.")
        for case_id, (lam, features, cost, model) in enumerate(CASES):
            bank_id, width = FEATURES[features]
            j = INDEX_LAMBDA[lam]
            xt, xv = a[:,j,bank_id,-width:], b[:,j,bank_id,-width:]
            estimate = classifier(model, cost).fit(xt, y[train]).predict(xv)
            estimates[case_id, test] = estimate
            test_zero[case_id] += int(np.all(xv == 0., axis=1).sum())
            const_train_folds[case_id] += int((np.ptp(xt, axis=0) == 0.).all())
        print(f"PDE_DEV1000_PROGRESS {mode} {i}/{len(folds)}", flush=True)
    if mode == "synthetic":
        assert np.isin(estimates[:, sorted(observed)], [0, 1]).all()
        return None, None
    if len(observed) != len(y) or not np.isin(estimates, [0, 1]).all():
        raise RuntimeError("Incomplete development predictions.")
    results = []
    pos, neg = y == 1, y == 0
    for case_id, p in enumerate(estimates):
        lam, feature, cost, model = CASES[case_id]
        tp, tn = int((p[pos] == 1).sum()), int((p[neg] == 0).sum())
        results.append({
            "case": case_id, "lambda": lam, "feature": feature, "cost": cost, "classifier": model,
            "paper_classifier_defaults_only": cost == 1.0 and model == "rbf_raw_unweighted",
            "correct": tp+tn, "total": len(y), "accuracy": (tp+tn)/len(y),
            "tp":tp, "tn":tn, "fp":int(neg.sum())-tn, "fn":int(pos.sum())-tp,
            "sensitivity":tp/int(pos.sum()), "specificity":tn/int(neg.sum()),
            "balanced_accuracy":(tp/int(pos.sum())+tn/int(neg.sum()))/2,
            "held_out_exact_zero_vectors":int(test_zero[case_id]),
            "constant_training_feature_folds":int(const_train_folds[case_id]),
        })
    return results, len({p.tobytes() for p in estimates})


def write_csv(rows, dst):
    with dst.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def smoke():
    from .model import independent_fit, synthetic
    t = np.linspace(0, 1, 80)
    surface = np.sin(2*t[:,None] + 3*t) + np.cos(4*t[:,None] - t)
    _, dense = independent_fit(surface, 0.04, return_dense=True)
    candidate = bank(surface, 0.04)
    assert candidate.shape == (10,2,6)
    np.testing.assert_allclose(dense, candidate[INDEX_LAMBDA[1e-5], 0], rtol=1e-11, atol=1e-13)
    assert np.all(np.count_nonzero(candidate[:,1], axis=1) <= np.count_nonzero(candidate[:,0],axis=1))
    examples, y = synthetic()
    evaluate(examples[:6], y[:6], [(np.arange(4), np.arange(4,6))], "synthetic")
    print("PDE_DEV1000_SYNTHETIC_OK", flush=True)


def run(args):
    from . import config
    from .public_data import public_parcels

    config.DATA = args.private_dir
    config.DATA.mkdir(parents=True, exist_ok=True)
    blocks, y, manifest = public_parcels(40, lambda *_: None)
    if len(blocks) != 40 or y.shape != (40,) or np.bincount(y, minlength=2).tolist() != [20,20]:
        raise RuntimeError("Unexpected public cohort size or balance.")
    if manifest["dataset_fingerprint"] != COHORT_FINGERPRINT:
        raise RuntimeError("Public cohort fingerprint changed; no score produced.")
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    header = {
        "protocol":PROTOCOL, "n_cases":len(CASES), "n_classification_fits":len(CASES)*45,
        "evaluation_status":"development only; same repeatedly used 40 subjects, no nested or external validation",
        "loo_warning":"On an exactly balanced cohort, the held-out class is always the training minority in ordinary LOO. Extreme LOO scores can occur without input signal; require class-balanced or external verification.",
        "cohort":manifest["dataset_fingerprint"], "parcels":manifest["raw_parcels_sha256"],
        "environment":{"cpu":os.environ.get("AUDIT_CPU","unknown"),"python":platform.python_version(),"platform":platform.platform()},
        "settings":{"seed":42,"fft":"ceil","curve":"pinned reference","PCA_UMAP":"outer training only",
                    "relative_threshold":THRESHOLD,"ridge_lambdas":LAMBDAS,"classifier_costs":COSTS,
                    "feature_sets":FEATURES,"classifier_profiles":CLASSIFIERS},
    }
    mode_rows, mode_meta = {}, {}
    for mode in ("fivefold","loo"):
        folds = fold_plan(y, mode)
        rows, unique = evaluate(blocks,y,folds,mode)
        mode_rows[mode] = rows
        write_csv(rows, args.summary_dir / f"{mode}.csv")
        best = max(rows,key=lambda r:(r["correct"],-r["case"]))
        mode_meta[mode] = {"split_digest":split_digest(folds),"unique_prediction_patterns":unique,
                           "best_observed_development":best,
                           "n_at_least_70":sum(r["correct"]>=28 for r in rows),
                           "n_at_least_75":sum(r["correct"]>=30 for r in rows)}
        (args.summary_dir / f"{mode}.json").write_text(json.dumps(header | {mode:mode_meta[mode]},indent=2)+"\n")
        print("PDE_DEV1000_PART",json.dumps({"mode":mode}|mode_meta[mode]),flush=True)
    by_case = list(zip(mode_rows["fivefold"],mode_rows["loo"],strict=True))
    assert all(left["case"]==right["case"] for left,right in by_case)
    def count_both(n): return sum(min(a["correct"],b["correct"])>=n for a,b in by_case)
    joint = max(by_case,key=lambda ab:(min(ab[0]["correct"],ab[1]["correct"]),ab[0]["correct"]+ab[1]["correct"],-ab[0]["case"]))
    summary = header | mode_meta | {"both_at_least_70_descriptive":count_both(28),
                                   "both_at_least_75_descriptive":count_both(30),
                                   "highest_observed_joint_development":dict(zip(("fivefold","loo"),joint))}
    (args.summary_dir / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("PDE_DEV1000_SUMMARY",json.dumps(summary),flush=True)


def main():
    assert len(CASES)==len(set(CASES))==1000
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("smoke")
    actual=sub.add_parser("run")
    actual.add_argument("--private-dir",type=Path,required=True)
    actual.add_argument("--summary-dir",type=Path,required=True)
    args=parser.parse_args()
    smoke() if args.command=="smoke" else run(args)


if __name__=="__main__":
    main()
