"""Replay archived NYU classifiers from the private checkpoint. Export aggregates only."""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

EXPECTED = "715b55374ceffd97965db94b44bcfc8f16110d1a0fbef3f9ded3a23dac29a32a"


def ranking(x, y, test=None):
    """Ridge RFE, unpenalized intercept. Remove one coefficient per step."""
    center = x.mean(axis=0)
    x = x - center
    target = 2*y.astype(float)-1
    bias = target.mean()
    rhs = x.T @ (target-bias)
    inv = np.linalg.inv(x.T @ x + 1.5*np.eye(x.shape[1]))
    keep = np.arange(x.shape[1])
    order, pred = [], []
    while len(keep):
        beta = inv @ rhs[keep]
        if test is not None:
            pred.append(int((test-center)[keep] @ beta + bias > 0))
        j = np.argmin(beta*beta)
        order.append(int(keep[j]))
        col = inv[:, j]
        inv -= np.outer(col, col)/inv[j, j]
        inv = np.delete(np.delete(inv, j, axis=0), j, axis=1)
        keep = np.delete(keep, j)
    return order[::-1], pred[::-1]


def select(x, y):
    """Choose size by leave-one-out. Rerank on the supplied sample."""
    counts = np.zeros(x.shape[1])
    for i in range(len(y)):
        subset = np.arange(len(y)) != i
        _, predictions = ranking(x[subset], y[subset], x[i])
        counts += np.equal(predictions, y[i])
    order, _ = ranking(x, y)
    return sorted(order[:1+int(counts.argmax())])


def load(archive):
    with zipfile.ZipFile(archive) as z:
        raw = z.read("fMRI_Pipeline_Lab/data/features_226.npz")
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Expected the archived 226-person checkpoint, in study order")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return data["cbc"], data["pde"][:, [4, 5]], data["y"].astype(int)


def roc_grid(y, p):
    """Retain both ends of every vertical step on the shared control grid."""
    x, t, _ = roc_curve(y, p, drop_intermediate=False)
    grid = np.arange(1 + int((y == 0).sum()))
    coord = np.rint(x*grid[-1]).astype(int)
    # If tied scores span several controls, interpolate the segment.
    low = np.interp(grid, coord, t)
    high = low.copy()
    values, first = np.unique(coord, return_index=True)
    low[values] = t[first]
    auc = roc_auc_score(y, p)
    if not np.isclose(np.mean((high[:-1]+low[1:])/2), auc):
        raise ValueError("ROC area mismatch")
    return np.stack([low, high], axis=1)


def one_repeat(task):
    seed, archive, selected = task
    x, pde, y = load(archive)
    matrices = dict(all=x, pde=pde, global_selection=x[:, selected], training_selection=x)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y))
    rows, curves, selection_check = {}, {}, []
    for key, matrix in matrices.items():
        prob, pred = np.zeros(len(y)), np.empty_like(y)
        fixed_prob = np.zeros(len(y))
        acc = []
        for tr, te in folds:
            f = matrix
            if key == "training_selection":
                indices = select(x[tr], y[tr])
                f = x[:, indices]
            fit = SVC(C=2.5, kernel="rbf", probability=True, random_state=seed).fit(f[tr], y[tr])
            pred[te] = fit.predict(f[te])
            prob[te] = fit.predict_proba(f[te])[:, 1]
            acc.append(float(np.mean(pred[te] == y[te])))
            if key == "training_selection" and seed < 10:
                # Original 10-repeat sensitivity analysis used calibration seed 0.
                old = SVC(C=2.5, kernel="rbf", probability=True, random_state=0).fit(f[tr], y[tr])
                fixed_prob[te] = old.predict_proba(f[te])[:, 1]
                selection_check.append([len(indices), acc[-1]])
        rows[key] = [float(np.mean(acc)), int((pred == y).sum()), float(roc_auc_score(y, prob))]
        curves[key] = roc_grid(y, prob)
    check = [selection_check, float(roc_auc_score(y, fixed_prob))] if seed < 10 else None
    return seed, rows, curves, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="A new directory outside your study package")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 200:
        parser.error("Use 1 to 200 repeats")
    x, _, y = load(args.archive)
    selected = select(x, y)  # intentionally leaked comparison, never use for model choice
    if len(selected) != 39:
        raise ValueError("Historical ranking differs from the expected 39 entries")
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [(seed, args.archive, selected) for seed in range(args.repeats)]
    curves, rows, checks = {}, [], []
    with ProcessPoolExecutor(args.workers) as pool, (args.output/"progress.jsonl").open("w") as log:
        for seed, metrics, roc, check in pool.map(one_repeat, tasks):
            rows.append(metrics)
            if check is not None:
                checks.append(check)
            for key, arr in roc.items():
                curves.setdefault(key, []).append(arr)
            print(json.dumps([seed, metrics, check, {key: a.tolist() for key,a in roc.items()}]), file=log, flush=True)
            if seed < 2 or (seed+1)%10==0:
                print("Completed", seed+1, "of", args.repeats, flush=True)
    result = {"repeats": len(rows), "controls": int((y == 0).sum()), "participants": len(y)}
    for key in curves:
        result[key] = {"scores": [r[key] for r in rows],
                       "mean_roc": np.mean(curves[key], axis=0).round(10).tolist()}
    result["sensitivity_seed0"] = [r[1] for r in checks]
    (args.output/"nyu.json").write_text(json.dumps(result, indent=1)+"\n")
    print("Finished. Only repeat summaries and mean curves are needed for the figures.")


if __name__ == "__main__":
    main()
