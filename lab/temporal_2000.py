"""Prespecified 2,000 temporal development settings on public-40 only.

This is a second development screen, not an independent or nested score.
All time-domain quantities use samples and all spectral bands are relative
to the sample rate; this deliberately does not infer scanner-specific TR.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from itertools import product

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from lab import broad_development as broad
from lab.nested_connectivity import OUTER_SEED, fetch_blocks

DEV_SHA = "3d33d692a11d425716cc3dfd7e921d687bc004f2357fc6eae8faccb96c2df69d"
FIVE_FOLD_SHA = "599f47e23a730a03a3ffa327363fca7ef04c8f344b9b8727bc1cbd26939c3709"
PAIR_SEED = 202612220200
SCHEMES = ("stratified_fivefold", "balanced_leave_pair_out")
SHARDS = {
    "acf-spectral": ("autocorrelation", "spectral_shape"),
    "increments-lagged": ("increments", "lagged_connectivity"),
    "dynamic": ("dynamic_edges", "dynamic_nodes"),
    "event-hybrid": ("cofluctuation_contrast", "temporal_static_hybrid"),
}
REDUCERS = (tuple(("anova", k) for k in (20, 40, 80, 160, 240, 400)) +
            tuple(("pca", k) for k in (4, 8, 12)) + (("all", 0),))
MODELS = (tuple(("ridge", a, "") for a in (.03, .1, .3, 1., 3., 10., 30., 100.)) +
          tuple(("logit", c, p) for c, p in product((.03, .1, .3, 1.), ("l1", "l2"))) +
          tuple(("rbf", c, g) for c, g in product((.1, 1., 10.), (.25, "scale", 4.))))
REP_ORDER = tuple(r for entries in SHARDS.values() for r in entries)
FULL_GRID = tuple(product(REP_ORDER, REDUCERS, MODELS))


def stable_z(x):
    centered = x - x.mean(axis=0)
    return centered / np.maximum(centered.std(axis=0), 1e-12)


def corr(x):
    z = stable_z(x)
    return np.clip((z.T @ z) / len(z), -1., 1.)


def acf(x):
    result = []
    for lag in (1, 2, 4, 8, 16):
        result.append((stable_z(x[lag:]) * stable_z(x[:-lag])).mean(axis=0))
    return np.concatenate(result)


def spectral(x):
    z = stable_z(x) * np.hanning(len(x))[:, None]
    frequencies = np.fft.rfftfreq(len(x))[1:]
    energy = np.abs(np.fft.rfft(z, axis=0)[1:]) ** 2
    fraction = energy / np.maximum(energy.sum(axis=0), 1e-12)
    bounds = (0., .025, .06, .125, .25, .500001)
    sums = [fraction[(frequencies >= lo) & (frequencies < hi)].sum(axis=0)
            for lo, hi in zip(bounds, bounds[1:])]
    centroid = frequencies @ fraction
    entropy = -(fraction * np.log(np.maximum(fraction, 1e-12))).sum(axis=0) / np.log(len(frequencies))
    return np.concatenate(sums + [centroid, entropy])


def increments(x):
    z = stable_z(x)
    features = []
    for lag in (1, 2, 4, 8):
        dx = z[lag:] - z[:-lag]
        features.extend((np.mean(np.abs(dx), axis=0), np.sqrt(np.mean(dx**2, axis=0))))
    second = np.diff(z, n=2, axis=0)
    features.append(np.sqrt(np.mean(second**2, axis=0)))
    return np.concatenate(features)


def lagged(x, edges):
    fields = []
    for lag in (1, 3):
        f, b = stable_z(x[lag:]), stable_z(x[:-lag])
        directed = f.T @ b / len(f)
        fields.append(((directed + directed.T) * .5)[edges])
        fields.append(((directed - directed.T) * .5)[edges])
    return np.concatenate(fields)


def dynamic(x, edges, *, nodes=False):
    # Four deterministic relative windows; no label or scanner metadata.
    matrices = np.stack([corr(w) for w in np.array_split(x, 4, axis=0)])
    if nodes:
        strength = (np.abs(matrices).sum(axis=2) -
                    np.abs(np.diagonal(matrices, axis1=1, axis2=2))) / (x.shape[1] - 1)
        return np.concatenate((strength.mean(axis=0), strength.std(axis=0),
                               np.abs(np.diff(strength, axis=0)).mean(axis=0),
                               np.ptp(strength, axis=0), np.median(strength, axis=0)))
    values = np.arctanh(np.clip(matrices[:, edges[0], edges[1]], -.999999, .999999))
    return np.concatenate((values.std(axis=0), np.abs(np.diff(values, axis=0)).mean(axis=0)))


def contrast(x, edges):
    z2 = stable_z(x) ** 2
    coactivation_energy = .5 * ((z2.sum(axis=1) ** 2) - (z2**2).sum(axis=1))
    ordered = np.argsort(coactivation_energy, kind="stable")
    tail = max(5, len(x)//4)
    return (corr(x[ordered[-tail:]]) - corr(x[ordered[:tail]]))[edges]


def features(x, name):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 30 or x.shape[1] <= 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite per-subject time-by-parcel matrix, at least 30 frames")
    edge = np.triu_indices(x.shape[1], k=1)
    if name == "autocorrelation":
        z = acf(x)
    elif name == "spectral_shape":
        z = spectral(x)
    elif name == "increments":
        z = increments(x)
    elif name == "lagged_connectivity":
        z = lagged(x, edge)
    elif name == "dynamic_edges":
        z = dynamic(x, edge)
    elif name == "dynamic_nodes":
        z = dynamic(x, edge, nodes=True)
    elif name == "cofluctuation_contrast":
        z = contrast(x, edge)
    elif name == "temporal_static_hybrid":
        static = np.abs(corr(x))
        strength = (static.sum(axis=1) - np.diag(static)) / (x.shape[1] - 1)
        z = np.concatenate((acf(x), spectral(x), strength))
    else:
        raise ValueError("Unknown frozen representation")
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("Invalid temporal feature vector")
    return z


def hash_splits(folds):
    encoded = json.dumps([(a.tolist(), b.tolist()) for a, b in folds], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def split_schemes(y):
    if len(y) != 40 or np.bincount(y).tolist() != [20,20]:
        raise ValueError("Expected frozen balanced public-40")
    a = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=OUTER_SEED).split(y, y))
    rng = np.random.default_rng(PAIR_SEED)
    controls = rng.permutation(np.flatnonzero(y == 0))
    cases = rng.permutation(np.flatnonzero(y == 1))
    all_rows = np.arange(len(y))
    b = []
    for n, p in zip(controls, cases):
        test = np.sort(np.array([n,p], dtype=int))
        train = np.setdiff1d(all_rows, test, assume_unique=True)
        if np.bincount(y[test]).tolist() != [1,1] or np.bincount(y[train]).tolist() != [19,19]:
            raise RuntimeError("Unbalanced paired split")
        b.append((train, test))
    for folds in (a,b):
        if sorted(np.concatenate([te for _, te in folds]).tolist()) != all_rows.tolist():
            raise RuntimeError("Each subject must be held out exactly once per scheme")
    return dict(zip(SCHEMES, (a,b)))


def score_grid(x, y, folds, reducers, models):
    pred = np.full((len(reducers)*len(models),len(y)),-1,dtype=np.int8)
    for tr, te in folds:
        scale = StandardScaler()
        z0, z1 = scale.fit_transform(x[tr]), scale.transform(x[te])
        for k,(family,size) in enumerate(reducers):
            if family == "all":
                xa, xb = z0,z1
            else:
                transform = SelectKBest(f_classif,k=size) if family == "anova" else PCA(n_components=size,svd_solver="full")
                xa, xb = transform.fit_transform(z0,y[tr]), transform.transform(z1)
            for j, model in enumerate(models):
                pred[k*len(models)+j,te] = broad.model_new(model,xa).fit(xa,y[tr]).predict(xb)
    if (pred<0).any():
        raise RuntimeError("Incomplete temporal screen predictions")
    return pred


def control_results(blocks,y,splits):
    constant = {}
    for scheme, folds in splits.items():
        pr = np.full(len(y),-1,dtype=int)
        for tr, te in folds:
            n0, n1 = np.bincount(y[tr])
            pr[te] = int(n1 < n0)  # minority rule, tie chooses a fixed zero label
        constant[scheme] = int((pr == y).sum())
    if list(constant.values()) != [20,20]:
        raise RuntimeError("No-signal minority control unexpectedly exploited a split")
    prior = broad.feature_cache(blocks,("fisher_lw",))
    out = {}
    for scheme,folds in splits.items():
        p = broad.fits(y,"fisher_lw",prior,folds,(("anova",40),),(("ridge",10.,""),))[0]
        out[scheme] = broad.counts(p,y)[0]
    return {"constant_or_train_minority_correct": constant,
            "static_fisher_ridge_ordinal_2005_correct": out,
            "status": "controls_outside_2000_count"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard",choices=tuple(SHARDS))
    ap.add_argument("--private-cache",type=Path)
    ap.add_argument("--summary-dir",type=Path)
    ap.add_argument("--synthetic-check",action="store_true")
    args = ap.parse_args()
    if len(FULL_GRID) != 2000 or len(set(FULL_GRID)) != 2000:
        raise RuntimeError("Frozen temporal grid changed")
    if args.synthetic_check:
        rng = np.random.default_rng(632000)
        y = np.repeat([0,1],20)
        blocks = [rng.normal(size=(61,24)) for _ in y]
        # Test shape, fold balance, no cross-subject extraction, and real fit path.
        splits = split_schemes(y)
        for rep in REP_ORDER:
            x = np.stack([features(z,rep) for z in blocks])
            altered = blocks.copy()
            altered[-1] = altered[-1][::-1]
            modified = np.stack([features(z,rep) for z in altered])
            assert np.array_equal(x[:-1],modified[:-1])
            for f in splits.values():
                p = score_grid(x,y,f,(("anova",20),("pca",4)),(MODELS[0],MODELS[8],broad.PAPER_CLASSIFIER))
                assert p.shape == (6,40) and np.isin(p,[0,1]).all()
        print("TEMPORAL_2000_SYNTHETIC_OK (no scientific scores)")
        return
    if not (args.shard and args.private_cache and args.summary_dir):
        ap.error("--shard, --private-cache and --summary-dir are required")
    blocks, y, dataset = fetch_blocks(args.private_cache)
    if dataset["cohort_fingerprint"] != DEV_SHA or any(x.shape[1] != 100 for x in blocks):
        raise RuntimeError("Frozen public-40 inputs changed; no substitutes permitted")
    splits = split_schemes(y)
    fingerprints = {k:hash_splits(f) for k,f in splits.items()}
    if fingerprints[SCHEMES[0]] != FIVE_FOLD_SHA:
        raise RuntimeError("Standard fivefold partition differs from prior screen")
    controls = control_results(blocks,y,splits) if args.shard=="acf-spectral" else None
    rows = []
    signatures = [set(),set(),set()]
    for rep in SHARDS[args.shard]:
        x = np.stack([features(b,rep) for b in blocks])
        yhat = [score_grid(x,y,splits[scheme],REDUCERS,MODELS) for scheme in SCHEMES]
        for i,(reduce,model) in enumerate(product(REDUCERS,MODELS)):
            pair = tuple(p[i].tobytes() for p in yhat)
            signatures[0].add(pair[0])
            signatures[1].add(pair[1])
            signatures[2].add(pair)
            a,b = (broad.counts(p[i],y) for p in yhat)
            rows.append({"ordinal":250*REP_ORDER.index(rep)+i,"representation":rep,
                         "reduce":reduce[0],"dimension":reduce[1],"model":model[0],
                         "parameter":model[1],"variant":model[2],
                         "fivefold_correct":a[0],"fivefold_tp":a[1],"fivefold_tn":a[2],
                         "paired_correct":b[0],"paired_tp":b[1],"paired_tn":b[2]})
        print("TEMPORAL_REPRESENTATION_COMPLETED",rep,flush=True)
    if len(rows) != 500 or len({r["ordinal"] for r in rows}) != 500:
        raise RuntimeError("Incomplete temporal shard")
    def minimum(r):
        return min(r["fivefold_correct"],r["paired_correct"])
    ordered = sorted(rows,key=lambda r:(-minimum(r),-r["fivefold_correct"]-r["paired_correct"],-r["fivefold_correct"],r["ordinal"]))
    hist = {}
    for r in rows:
        key = f'{r["fivefold_correct"]}/{r["paired_correct"]}'
        hist[key] = hist.get(key,0)+1
    summary = {
        "shard":args.shard,"status":"development_screen_not_nested_or_external_validation",
        "dataset":dataset,"split_fingerprints":fingerprints,"balanced_pair_seed":PAIR_SEED,
        "pair_protocol":"each subject held out once in a deterministic case/control pair; every training set 19/19",
        "configurations":len(rows),"model_fits":len(rows)*25,"frozen_total_configurations":len(FULL_GRID),
        "unique_within_shard":{"fivefold":len(signatures[0]),"paired":len(signatures[1]),"joint":len(signatures[2])},
        "both_ge_28":sum(minimum(r)>=28 for r in rows),"both_ge_30":sum(minimum(r)>=30 for r in rows),
        "best_joint":ordered[0],"joint_histogram":hist,"unscored_by_grid_controls":controls,
        "platform":platform.platform(),
        "limitations":["public-40 reused repeatedly; metrics compared after multiple trials",
                       "no NYU holdout used; no new site validation",
                       "temporal features are measured in samples, not verified acquisition seconds",
                       "temporal connectivity features differ from the paper's PDE modeling"],
    }
    args.summary_dir.mkdir(parents=True,exist_ok=True)
    with (args.summary_dir/"scores.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.summary_dir/"summary.json").write_text(json.dumps(summary,indent=2))
    print("TEMPORAL_2000_SUMMARY",json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
