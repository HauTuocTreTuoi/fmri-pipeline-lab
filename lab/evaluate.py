"""Paired out-of-fold scores. No image downloads or disk reads here."""
import hashlib
import numpy as np
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.svm import SVC


def ridge_path(x, y, alpha=1.5):
    """Ridge RFE with leave-one-out accuracy computed by the linear smoother identity.

    Center for an unpenalized intercept. Each deletion downdates the inverse
    normal matrix by a Schur complement. Ties in score prefer fewer features.
    This scores a common elimination path, not a nested estimate of performance.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=0)
    target = 2. * y - 1.
    cols = np.arange(x.shape[1])
    inv = np.linalg.inv(x.T @ x + alpha * np.eye(len(cols)))
    best, score = cols.copy(), -1
    while len(cols):
        a = x[:, cols]
        smooth = a @ inv
        coef = smooth.T @ target
        fit = target.mean() + a @ coef
        diag = (smooth * a).sum(axis=1) + 1 / len(y)
        pred = target - (target - fit) / np.maximum(1 - diag, 1e-12)
        acc = np.mean((pred > 0) == y)
        if acc >= score:
            score, best = acc, cols.copy()
        k = np.argmin(np.abs(coef))
        keep = np.arange(len(cols)) != k
        v = inv[keep, k]
        inv = inv[keep][:, keep] - np.outer(v, v) / inv[k, k]
        cols = cols[keep]
    return best


def classify(cbc, pde, y, c, update):
    n = len(y)
    p = pde if c["terms"] == "six" else pde[:, -2:]
    branches = {"all": cbc, "pde": p}
    selected = None
    if c["selection"] == "benchmark":
        update(80, "Ranking connections across the cohort")
        selected = ridge_path(cbc, y)
        branches["selected"] = cbc[:, selected]
    elif c["selection"] == "within":
        branches["selected"] = cbc

    def predict(x, train, test):
        model = SVC(kernel=c["kernel"], C=c["cost"], gamma="scale")
        return model.fit(x[train], y[train]).predict(x[test])

    outputs = {k: dict(scores=[], balanced=[], folds=[], predictions=[], loo=None)
               for k in branches}
    selected_counts = []
    splits = hashlib.sha256()
    for i in range(c["repeats"]):
        seed = c["splitSeed"] + i if c["shuffle"] else None
        cv = StratifiedKFold(c["folds"], shuffle=c["shuffle"], random_state=seed)
        predictions = {k: np.zeros(n, dtype=int) for k in branches}
        fold_scores = {k: [] for k in branches}
        for j, (train, test) in enumerate(cv.split(cbc, y)):
            splits.update(np.asarray([i, j, len(test), *test], dtype="<i4").tobytes())
            for k, a in branches.items():
                if k == "selected" and selected is None:
                    subset = ridge_path(a[train], y[train])
                    selected_counts.append(len(subset))
                    a = a[:, subset]
                pr = predict(a, train, test)
                predictions[k][test] = pr
                fold_scores[k].append(float(np.mean(pr == y[test]) * 100))
        for k, pr in predictions.items():
            out = outputs[k]
            out["scores"].append(float(np.mean(fold_scores[k])))
            out["folds"].append(fold_scores[k])
            out["balanced"].append(float(100 * balanced_accuracy_score(y, pr)))
            out["predictions"].append(pr.tolist())
            if not i:
                out["matrix"] = confusion_matrix(y, pr, labels=[0, 1]).tolist()
        update(81 + int(13 * (i+1) / c["repeats"]),
               f"Scoring repeat {i+1} of {c['repeats']}")

    for k, x in branches.items():
        out = outputs[k]
        out["mean"] = float(np.mean(out["scores"]))
        out["balancedMean"] = float(np.mean(out["balanced"]))
        if k == "selected" and selected is None:
            continue
        update(95, f"Leave-one-out validation · {k}")
        pr = np.zeros(n, dtype=int)
        for train, test in LeaveOneOut().split(x):
            pr[test] = predict(x, train, test)
        out["loo"] = float(100 * np.mean(y == pr))
    return {"splitDigest": splits.hexdigest(), "branches": outputs, "chosen": [] if selected is None else selected.tolist(),
            "foldSizes": selected_counts}
