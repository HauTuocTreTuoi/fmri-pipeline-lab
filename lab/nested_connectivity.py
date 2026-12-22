"""Locked nested validation on a new public ADHD-40 connectivity reconstruction.

Do not use this score to select hardware, a cohort, a seed, or any reported
model family. Scanner generalization is not established by subject splits.
No subject records, arrays, predictions or IDs are included in the report.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.covariance import LedoitWolf, OAS
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneOut, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

OUTER_SEED = 42
INNER_SEED = 20261222
NAMES = ("pearson", "ledoit_wolf", "oas")
GOAL_CORRECT = 28


def fetch_blocks(cache):
    """Use the audit cohort and per-subject parcels without computing group PCA."""
    from lab import public_data
    cache.mkdir(parents=True, exist_ok=True)
    selected, overlap = public_data.select(40, lambda *_: None)
    lookup = public_data.atlas_lookup(cache)
    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks = list(pool.map(lambda item: public_data.series(item, lookup, cache), selected))
    labels = np.array([item[1] for item in selected], dtype=int)
    if len({item[0] for item in selected}) != 40 or np.bincount(labels).tolist() != [20, 20]:
        raise RuntimeError("Expected 40 unique subjects, 20 per label; no substitute cohort")
    fingerprint = hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest()
    return blocks, labels, {"cohort_fingerprint": fingerprint, "nilearn_id_overlap": overlap,
                            "n": 40, "class_totals": [20, 20]}


def connectivity(blocks):
    p = blocks[0].shape[1]
    ix = np.triu_indices(p, k=1)
    bank = np.empty((len(blocks), len(NAMES), len(ix[0])), dtype=np.float64)
    for i, x in enumerate(blocks):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != p or not np.isfinite(x).all():
            raise ValueError("Unexpected independently extracted parcel matrix")
        covariances = (np.cov(x, rowvar=False), LedoitWolf().fit(x).covariance_, OAS().fit(x).covariance_)
        for j, cov in enumerate(covariances):
            d = np.sqrt(np.diag(cov))
            if (d <= 0).any():
                raise ValueError("Degenerate subject covariance")
            bank[i, j] = (cov / d[:, None] / d[None, :])[ix]
    return bank


def from_bank(x, *, index):
    return x[:, index, :]


def pipeline_and_grid():
    logistic = LogisticRegression(solver="liblinear", max_iter=10000, random_state=0, class_weight="balanced")
    ridge = RidgeClassifier(solver="lsqr", tol=1e-6, class_weight="balanced")
    rbf = SVC(kernel="rbf", class_weight="balanced")
    reps = [{"index": i} for i in range(len(NAMES))]
    Cs = [.1, 1.]
    dims = [
        {"reduce": [SelectKBest(score_func=f_classif)], "reduce__k": [50, 250, "all"]},
        {"reduce": [PCA(svd_solver="full")], "reduce__n_components": [8]},
    ]
    models = [
        {"model": [logistic], "model__penalty": ["l2"], "model__C": Cs},
        {"model": [logistic], "model__penalty": ["l1"], "model__C": [1.]},
        {"model": [ridge], "model__alpha": [1., 100.]},
        {"model": [rbf], "model__C": Cs, "model__gamma": ["scale"]},
    ]
    grid = [{"representation__kw_args": reps, **d, **m} for d in dims for m in models]
    pipe = Pipeline([("representation", FunctionTransformer(from_bank, validate=False)),
                     ("scale", StandardScaler()), ("reduce", "passthrough"), ("model", ridge)])
    return pipe, grid


def describe(params):
    reduce = params["reduce"]
    desc = {"representation": NAMES[params["representation__kw_args"]["index"]],
            "reduction": type(reduce).__name__, "classifier": type(params["model"]).__name__}
    return desc | {k: v for k, v in params.items() if k.startswith(("reduce__", "model__"))}


def fit_nested(x, y, *, scheme, smoke=False):
    pipe, grid = pipeline_and_grid()
    if smoke:
        grid = [{"representation__kw_args": [{"index": i} for i in range(3)],
                 "reduce": [PCA(svd_solver="full")], "reduce__n_components": [5],
                 "model": [RidgeClassifier(solver="lsqr", tol=1e-6, class_weight="balanced")], "model__alpha": [1.]}]
    size = len(ParameterGrid(grid))
    fivefold = scheme == "stratified_fivefold"
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=OUTER_SEED) if fivefold else LeaveOneOut()
    outer = list(splitter.split(x, y))
    split_fingerprint = hashlib.sha256(json.dumps([(a.tolist(), b.tolist()) for a, b in outer],
                                                  separators=(",", ":")).encode()).hexdigest()
    predicted = np.full(len(y), -1, dtype=int)
    folds = []
    for k, (tr, te) in enumerate(outer):
        if ((predicted[te] >= 0).any() or np.intersect1d(tr, te).size or
            (fivefold and np.bincount(y[te]).tolist() != [4, 4]) or
            (not fivefold and len(te) != 1)):
            raise RuntimeError("Invalid outer split")
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=INNER_SEED + k)
        search = GridSearchCV(pipe, grid, cv=inner, scoring="balanced_accuracy",
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(x[tr], y[tr])
        predicted[te] = search.predict(x[te])
        if fivefold:
            folds.append({
                "fold": k + 1,
                "outer_n": len(te),
                "accuracy": float(accuracy_score(y[te], predicted[te])),
                "auc": float(roc_auc_score(y[te], search.decision_function(x[te]))),
                "best_inner_balanced_accuracy": float(search.best_score_),
                "inner_selected": describe(search.best_params_),
            })
    if (predicted < 0).any():
        raise RuntimeError("Missing held-out predictions")
    tn, fp, fn, tp = map(int, confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    return {"scheme": scheme, "grid_candidates": size, "inner_model_fits": size * 4 * len(outer),
            "outer_folds": len(outer), "inner_folds": 4,
            "outer_seed": OUTER_SEED if fivefold else None, "inner_seed_base": INNER_SEED,
            "outer_split_fingerprint": split_fingerprint, "n": len(y),
            "correct": tn + tp, "accuracy": float(accuracy_score(y, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "mean_outer_fold_auc": float(np.mean([f["auc"] for f in folds])) if fivefold else None,
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "goal_correct": GOAL_CORRECT, "met_goal": (tn + tp) >= GOAL_CORRECT,
            "folds": folds if fivefold else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-cache", type=Path)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--synthetic-check", action="store_true")
    args = ap.parse_args()
    pipe, grid = pipeline_and_grid()
    if len(ParameterGrid(grid)) != 84:
        raise RuntimeError("Prespecified candidate grid changed")
    if args.synthetic_check:
        rng = np.random.default_rng(101)
        y = np.repeat([0, 1], 20)
        blocks = [rng.standard_normal((50, 10)) for _ in y]
        for x, label in zip(blocks, y):
            if label:
                x[:, 1] += 3 * x[:, 0]
        x = connectivity(blocks)
        for scheme, expected in [("stratified_fivefold", 5), ("leave_one_out", 40)]:
            result = fit_nested(x, y, scheme=scheme, smoke=True)
            assert result["n"] == 40 and result["outer_folds"] == expected and result["grid_candidates"] == 3
        print("SYNTHETIC_CHECK_OK (no scientific score)")
        return
    if args.private_cache is None or args.summary is None:
        ap.error("--private-cache and --summary required unless --synthetic-check")
    blocks, y, dataset = fetch_blocks(args.private_cache)
    print("NESTED_SEARCH_START", json.dumps({"provenance": dataset,
          "candidates": len(ParameterGrid(grid)), "outer_folds": [5, 40], "inner_folds": 4}), flush=True)
    x = connectivity(blocks)
    results = {}
    for scheme in ("stratified_fivefold", "leave_one_out"):
        results[scheme] = fit_nested(x, y, scheme=scheme)
        print("NESTED_STAGE_COMPLETED", scheme, flush=True)
    summary = {
        "evaluations": results,
        "met_both_goals": all(v["met_goal"] for v in results.values()),
        "dataset": dataset,
        "features": "per-subject atlas-parcel correlation; no cohort-level ICA, PCA or UMAP before folds",
        "limitations": ["fixed public reconstruction is not the original cohort or PDE pipeline",
                        "one small balanced convenience cohort; no independent or site-blocked validation",
                        "between-site/scanner effects may contribute to accuracy",
                        "outer-fold scores are not independent estimates"],
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "cpu": platform.processor(),
                        "packages": {p: importlib.metadata.version(p)
                                     for p in ["numpy", "scipy", "scikit-learn", "nilearn"]}}}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    print("NESTED_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
