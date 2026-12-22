"""Fixed 5,184-configuration fMRI development screen on reused public subjects.

The two cross-validation routines below are only development diagnostics once
their reported scores are compared across configurations. This is not another
nested performance estimate and it never opens the separate NYU holdout.
"""
import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from lab.nested_connectivity import OUTER_SEED, GOAL_CORRECT, fetch_blocks
from lab.tangent_connectivity import build_features, covariance_bank, split_representation

SHARDS = {
    "raw-shrink": ("pearson", "corr_lw"),
    "shrink-fisher": ("corr_oas", "fisher_lw"),
    "partial": ("partial_lw", "partial_oas"),
    "tangent": ("tangent_lw", "tangent_oas"),
}
REDUCERS = (tuple(("anova", v) for v in (20, 40, 60, 100, 180, 300, 500)) +
            tuple(("pca", v) for v in (4, 8, 12, 16)) + (("all", 0),))
RIDGE = tuple(("ridge", a, "") for a in (.006, .01, .03, .1, .3, 1., 3., 10., 30., 100., 300., 1000.))
LOGIT = tuple(("logit", c, penalty) for c, penalty in product(
    (.001, .003, .01, .03, .1, .3, 1., 3., 10.), ("l1", "l2")))
RBF = tuple(("rbf", c, gamma) for c, gamma in product((.03, .1, .3, 1., 3., 10.), (.125, .5, "scale", 8.)))
MODELS = RIDGE + LOGIT + RBF
PAPER_CLASSIFIER = ("rbf", 1., "scale")
SCHEMES = ("stratified_fivefold", "leave_one_out")


def correlations(cov):
    diagonal = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    if not np.all(diagonal > 0):
        raise ValueError("Degenerate subject covariance")
    normalized = cov / diagonal[:, :, None] / diagonal[:, None, :]
    ix = np.triu_indices(cov.shape[1], k=1)
    return normalized[:, ix[0], ix[1]]


def feature_cache(blocks, reps):
    covs = covariance_bank(blocks)
    cache = {}
    if "pearson" in reps:
        cache["pearson"] = correlations(np.stack([np.cov(x, rowvar=False) for x in blocks]))
    if "corr_lw" in reps:
        cache["corr_lw"] = correlations(covs["lw"])
    if "corr_oas" in reps:
        cache["corr_oas"] = correlations(covs["oas"])
    if "fisher_lw" in reps:
        cache["fisher_lw"] = np.arctanh(np.clip(correlations(covs["lw"]), -.999999, .999999))
    return cache, build_features(covs)


def model_new(setting, x):
    family, value, variant = setting
    if setting == PAPER_CLASSIFIER:
        # Match sklearn's default classifier only; the data and preprocessing differ.
        return SVC()
    if family == "ridge":
        return RidgeClassifier(alpha=value, solver="cholesky", class_weight="balanced")
    if family == "logit":
        return LogisticRegression(C=value, penalty=variant, solver="liblinear", random_state=0,
                                  max_iter=5000, class_weight="balanced")
    denom = x.shape[1] * float(x.var())
    gamma = variant if variant == "scale" else float(variant) / (denom if denom > 0 else 1.)
    return SVC(C=value, kernel="rbf", gamma=gamma, class_weight="balanced")


def parts(y, scheme):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=OUTER_SEED) if scheme == SCHEMES[0] else LeaveOneOut()
    folds = list(splitter.split(y, y))
    encoded = json.dumps([(a.tolist(), b.tolist()) for a, b in folds], separators=(",", ":")).encode()
    return folds, hashlib.sha256(encoded).hexdigest()


def fits(y, rep, cache, folds, reducers, models):
    plain, computed = cache
    pred = np.full((len(reducers) * len(models), len(y)), -1, dtype=np.int8)
    filled = np.zeros(len(y), dtype=bool)
    for tr, te in folds:
        if filled[te].any() or np.intersect1d(tr, te).size:
            raise RuntimeError("Invalid development folds")
        if rep in plain:
            xa0, xb0 = plain[rep][tr], plain[rep][te]
        else:
            xa0, xb0 = split_representation(computed, rep, tr, te)
        yt = y[tr]
        scaler = StandardScaler()
        xa0, xb0 = scaler.fit_transform(xa0), scaler.transform(xb0)
        for k, (method, size) in enumerate(reducers):
            if method == "all":
                xa, xb = xa0, xb0
            else:
                transformer = SelectKBest(f_classif, k=size) if method == "anova" else PCA(n_components=size, svd_solver="full")
                xa, xb = transformer.fit_transform(xa0, yt), transformer.transform(xb0)
            for m, setting in enumerate(models):
                classifier = model_new(setting, xa)
                pr = classifier.fit(xa, yt).predict(xb)
                pred[k * len(models) + m, te] = pr
        filled[te] = True
    if not filled.all() or (pred < 0).any():
        raise RuntimeError("Incomplete development predictions")
    return pred


def counts(pred, y):
    pos, neg = y == 1, y == 0
    return (int((pred == y).sum()), int((pred[pos] == 1).sum()), int((pred[neg] == 0).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", choices=tuple(SHARDS))
    ap.add_argument("--private-cache", type=Path)
    ap.add_argument("--summary-dir", type=Path)
    ap.add_argument("--synthetic-check", action="store_true")
    args = ap.parse_args()
    frozen_reps = tuple(r for names in SHARDS.values() for r in names)
    full_grid = set(product(frozen_reps, REDUCERS, MODELS))
    if len(full_grid) != 5184 or len(frozen_reps) != 8 or len(MODELS) != 54:
        raise RuntimeError("Frozen 5,184-configuration grid changed")
    if args.synthetic_check:
        rng = np.random.default_rng(540)
        y = np.repeat([0, 1], 20)
        blocks = [rng.normal(size=(55, 24)) for _ in y]
        cache = feature_cache(blocks, frozen_reps)
        for rep in frozen_reps:
            for scheme in SCHEMES:
                folds, _ = parts(y, scheme)
                pr = fits(y, rep, cache, folds, (("pca", 4),), (RIDGE[0], LOGIT[0], PAPER_CLASSIFIER, RBF[0]))
                assert pr.shape == (4, 40) and np.isin(pr, [0, 1]).all()
        print("BROAD_SYNTHETIC_CHECK_OK (no scientific scores)")
        return
    if not (args.shard and args.private_cache and args.summary_dir):
        ap.error("--shard, --private-cache and --summary-dir are required")
    reps = SHARDS[args.shard]
    blocks, y, dataset = fetch_blocks(args.private_cache)
    cache = feature_cache(blocks, reps)
    splits = {scheme: parts(y, scheme) for scheme in SCHEMES}
    rows = []
    signatures = [set(), set(), set()]
    for rep in reps:
        outcomes = [fits(y, rep, cache, splits[scheme][0], REDUCERS, MODELS) for scheme in SCHEMES]
        for i, (red, setting) in enumerate(product(REDUCERS, MODELS)):
            pair = tuple(p[i].tobytes() for p in outcomes)
            signatures[0].add(pair[0])
            signatures[1].add(pair[1])
            signatures[2].add(pair)
            z = [counts(p[i], y) for p in outcomes]
            rows.append({"ordinal": 648 * frozen_reps.index(rep) + i,
                         "representation": rep, "reduce": red[0], "dimension": red[1],
                         "kind": setting[0], "value": setting[1], "variant": setting[2],
                         "paper_classifier_defaults_only": setting == PAPER_CLASSIFIER,
                         "fivefold_correct": z[0][0], "fivefold_tp": z[0][1], "fivefold_tn": z[0][2],
                         "loo_correct": z[1][0], "loo_tp": z[1][1], "loo_tn": z[1][2]})
        print("REPRESENTATION_COMPLETED", rep, flush=True)
    if len(rows) != 1296 or len({r["ordinal"] for r in rows}) != len(rows):
        raise RuntimeError("Incomplete or duplicated shard")
    ordered = sorted(rows, key=lambda r: (-min(r["fivefold_correct"], r["loo_correct"]),
                                          -r["fivefold_correct"]-r["loo_correct"],
                                          -r["fivefold_correct"], r["ordinal"]))
    top_five = max(rows, key=lambda r: (r["fivefold_correct"], r["loo_correct"], -r["ordinal"]))
    top_loo = max(rows, key=lambda r: (r["loo_correct"], r["fivefold_correct"], -r["ordinal"]))
    hit = [r for r in rows if min(r["fivefold_correct"], r["loo_correct"]) >= GOAL_CORRECT]
    joint_hist = {}
    for r in rows:
        key = f'{r["fivefold_correct"]}/{r["loo_correct"]}'
        joint_hist[key] = joint_hist.get(key, 0) + 1
    summary = {"shard": args.shard, "status": "development_screen_not_nested_or_external_validation",
               "dataset": dataset, "n_configurations": len(rows), "n_model_fits": len(rows) * 45,
               "split_fingerprints": {sc: splits[sc][1] for sc in SCHEMES},
               "frozen_total_configurations": len(full_grid),
               "unique_outcomes_within_shard": {"fivefold": len(signatures[0]), "loo": len(signatures[1]),
                                                  "joint": len(signatures[2])},
               "both_ge_28": len(hit), "one_configuration_best_joint": ordered[0],
               "best_fivefold": top_five, "best_loo": top_loo,
               "joint_correct_count_histogram": joint_hist, "platform": platform.platform()}
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    with (args.summary_dir / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.summary_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("BROAD_DEVELOPMENT_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
