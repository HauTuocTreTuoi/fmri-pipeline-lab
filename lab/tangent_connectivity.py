"""Frozen second public-40 development experiment; not external validation."""
import argparse
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf, OAS
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from lab.nested_connectivity import fetch_blocks, OUTER_SEED, INNER_SEED, GOAL_CORRECT

REPRESENTATIONS = ("tangent_oas", "tangent_lw", "partial_oas", "partial_lw")
REDUCERS = (("anova", 50), ("anova", 250), ("pca", 8))
MODELS = (("ridge", 1.), ("ridge", 100.), ("logit", .1), ("logit", 1.), ("rbf", 1.))
CANDIDATES = tuple(product(REPRESENTATIONS, REDUCERS, MODELS))
SCHEMES = ("stratified_fivefold", "leave_one_out")


def covariance_bank(blocks):
    values = [np.asarray(x, dtype=np.float64) for x in blocks]
    return {"oas": np.stack([OAS().fit(x).covariance_ for x in values]),
            "lw": np.stack([LedoitWolf().fit(x).covariance_ for x in values])}


def spectral(a, fn, *, floor=True):
    a = (a + a.T) * .5
    vals, vecs = np.linalg.eigh(a)
    if floor:
        vals = np.maximum(vals, max(vals[-1] * 1e-9, np.finfo(np.float64).tiny))
    return (vecs * fn(vals)) @ vecs.T


def partial(covs):
    ix = np.triu_indices(covs.shape[1], k=1)
    values = []
    for cov in covs:
        precision = spectral(cov, np.reciprocal)
        sd = np.sqrt(np.diag(precision))
        values.append((-precision / sd[:, None] / sd[None, :])[ix])
    return np.stack(values)


def build_features(bank):
    return {"cov": bank, "partial": {k: partial(v) for k, v in bank.items()}}


def split_representation(features, name, train, test):
    method, cov_type = name.split("_")
    if method == "partial":
        x = features["partial"][cov_type]
        return x[train], x[test]
    covs = features["cov"][cov_type]
    # The arithmetic-mean SPD reference is fit to train imaging only.
    # This is a log tangent map at that reference, not a Frechet mean estimator.
    ref = np.mean(covs[train], axis=0)
    whitener = spectral(ref, lambda x: x ** -.5)
    ix = np.triu_indices(ref.shape[0], k=0)
    def transform(rows):
        return np.stack([spectral(whitener @ covs[i] @ whitener, np.log)[ix] for i in rows])
    return transform(train), transform(test)


def reduce_split(x_train, x_test, y_train, option):
    kind, size = option
    scaler = StandardScaler()
    z_train, z_test = scaler.fit_transform(x_train), scaler.transform(x_test)
    reduce = SelectKBest(f_classif, k=size) if kind == "anova" else PCA(n_components=size, svd_solver="full")
    return reduce.fit_transform(z_train, y_train), reduce.transform(z_test)


def make_model(option):
    model, value = option
    common = {"class_weight": "balanced"}
    if model == "ridge":
        return RidgeClassifier(alpha=value, solver="lsqr", tol=1e-6, **common)
    if model == "logit":
        return LogisticRegression(C=value, random_state=0, solver="liblinear", max_iter=10000, **common)
    return SVC(C=value, kernel="rbf", gamma="scale", **common)


def choose(features, y, tr, outer_index, candidates):
    grid_scores = np.zeros(len(candidates), dtype=float)
    splits = StratifiedKFold(n_splits=4, shuffle=True, random_state=INNER_SEED + outer_index)
    for it, iv in splits.split(tr, y[tr]):
        atr, aval = tr[it], tr[iv]
        yt, yv = y[atr], y[aval]
        representations, reduced = {}, {}
        for no, (name, reduce, model) in enumerate(candidates):
            if name not in representations:
                representations[name] = split_representation(features, name, atr, aval)
            key = (name, reduce)
            if key not in reduced:
                reduced[key] = reduce_split(*representations[name], yt, reduce)
            xa, xb = reduced[key]
            trained = make_model(model).fit(xa, yt)
            grid_scores[no] += balanced_accuracy_score(yv, trained.predict(xb))
    best = int(np.argmax(grid_scores))  # predeclared tie-break: first in fixed grid order
    return candidates[best], float(grid_scores[best] / 4)


def evaluate(features, y, scheme, candidates):
    fivefold = scheme == "stratified_fivefold"
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=OUTER_SEED) if fivefold else LeaveOneOut()
    outer = list(splitter.split(y, y))
    pred = np.full(len(y), -1, dtype=int)
    rows = []
    for k, (tr, te) in enumerate(outer):
        if (pred[te] >= 0).any() or np.intersect1d(tr, te).size:
            raise RuntimeError("Invalid outer split")
        (rep, reduce, model), best_inner = choose(features, y, tr, k, candidates)
        xa, xb = reduce_split(*split_representation(features, rep, tr, te), y[tr], reduce)
        fitted = make_model(model).fit(xa, y[tr])
        pred[te] = fitted.predict(xb)
        if fivefold:
            rows.append({"fold": k + 1, "outer_n": int(te.size),
                         "accuracy": float(accuracy_score(y[te], pred[te])),
                         "auc": float(roc_auc_score(y[te], fitted.decision_function(xb))),
                         "inner_selected": [rep, reduce, model],
                         "best_inner_balanced_accuracy": best_inner})
    if (pred < 0).any():
        raise RuntimeError("Missing outer predictions")
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    split_hash = hashlib.sha256(json.dumps([(a.tolist(), b.tolist()) for a, b in outer],
                                            separators=(",", ":")).encode()).hexdigest()
    return {"scheme": scheme, "outer_split_fingerprint": split_hash,
            "outer_folds": len(outer), "inner_folds": 4,
            "candidates": len(candidates), "inner_model_fits": len(candidates) * 4 * len(outer),
            "n": len(y), "correct": tn + tp, "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "mean_outer_fold_auc": float(np.mean([r["auc"] for r in rows])) if fivefold else None,
            "met_goal": (tn + tp) >= GOAL_CORRECT, "folds": rows if fivefold else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-cache", type=Path)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--synthetic-check", action="store_true")
    args = ap.parse_args()
    if len(CANDIDATES) != 60:
        raise RuntimeError("Prespecified candidate grid changed")
    if args.synthetic_check:
        rng = np.random.default_rng(1363)
        y = np.repeat([0, 1], 20)
        blocks = [rng.standard_normal((48, 24)) for _ in y]
        bank = covariance_bank(blocks)
        features = build_features(bank)
        for rep in REPRESENTATIONS:
            tr = np.arange(39)
            te = np.array([39])
            changed = {k: v.copy() for k, v in bank.items()}
            for v in changed.values():
                v[39, 0, 0] *= 2
            z0, test0 = split_representation(features, rep, tr, te)
            z1, test1 = split_representation(build_features(changed), rep, tr, te)
            assert np.array_equal(z0, z1) and not np.array_equal(test0, test1)
        for scheme, n in zip(SCHEMES, [5, 40]):
            result = evaluate(features, y, scheme, [CANDIDATES[0]])
            assert result["n"] == 40 and result["outer_folds"] == n
        print("TANGENT_SYNTHETIC_CHECK_OK (no scientific score)")
        return
    if not args.private_cache or not args.summary:
        ap.error("Require --private-cache and --summary outside synthetic mode")
    blocks, y, manifest = fetch_blocks(args.private_cache)
    print("TANGENT_DEVELOPMENT_START", json.dumps({"dataset":manifest, "candidate_grid":60}), flush=True)
    features = build_features(covariance_bank(blocks))
    results = {}
    for scheme in SCHEMES:
        results[scheme] = evaluate(features, y, scheme, CANDIDATES)
        print("TANGENT_STAGE_COMPLETED", scheme, flush=True)
    summary = {"status": "development_on_reused_cohort_not_external_validation",
               "dataset": manifest, "evaluations": results,
               "met_both_goals": all(v["met_goal"] for v in results.values()),
               "target": {"correct_in_each": GOAL_CORRECT, "total_in_each": 40},
               "reference": "within-split arithmetic mean covariance, log tangent map at reference",
               "limitations": ["same public-40 subjects were already analyzed",
                               "no site-blocked or truly independent validation",
                               "site/scanner effects can generalize within subject splits",
                               "does not rebuild the paper's CanICA/UMAP/PDE method"]}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    print("TANGENT_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
