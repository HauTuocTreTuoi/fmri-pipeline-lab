"""Compare UMAP graph interventions on one reopened, public ADHD-40 reconstruction."""
from __future__ import annotations

import argparse
import contextlib
from decimal import Decimal
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import struct

# Environment is pinned by the workflow before native imports.
import numba
import numpy as np
from nilearn.connectome import ConnectivityMeasure
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.svm import SVC
import umap
import umap.umap_ as uu

from . import config, model, public_data
from .graph_replay_kernels import rounded_exp_f32, reference_calibration, reference_membership, _reference_exp
from .paper_replay import ceil_filter
from .repro_diagnostic import C, environment, hash_array, quiet, scores
from .umap_epoch_trace import exact_digest, fit_surface_trace

ARMS = ("native_graph", "calibration_only", "edge_only", "both")
CURVE = (1.5769434601962196, 0.8950608779914887)
COHORT = "3d33d692a11d425716cc3dfd7e921d687bc004f2357fc6eae8faccb96c2df69d"
SPLIT = "5a6c21b03bf5cd24cc0e8216ad2f28ba5a0330e5fe046e4f560578a2acbbfd1d"
SETTINGS = {**C, "fft_rule": "ceil", "curve_ieee754": [struct.pack(">d", v).hex() for v in CURVE]}


def roll(vals):
    return hashlib.sha256(b"".join(bytes.fromhex(x) for x in vals)).hexdigest()


def mechanics(arm, blocks):
    calibration = arm in ("calibration_only", "both")
    edges = arm in ("edge_only", "both")
    cls = umap.UMAP
    prev_compute, prev_smooth = uu.compute_membership_strengths, uu.smooth_knn_dist
    prev_fit, prev_spectral = cls.fit, uu.spectral_layout
    prev_optimize = uu.optimize_layout_euclidean
    stages, previous = {}, {}
    phases = {"fit": {}, "transform": {}}
    signature = inspect.signature(prev_optimize)

    def capture(phase, **arrays):
        for key, a in arrays.items():
            phases[phase].setdefault(key, []).append(exact_digest(a))

    def smooth(distances, k, *args, **kwargs):
        return (reference_calibration if calibration else prev_smooth)(distances, k, *args, **kwargs)

    def membership(ids, dists, sigmas, rhos, return_dists=False, bipartite=False):
        phase = "transform" if bipartite else "fit"
        out = (reference_membership if edges else prev_compute)(
            ids, dists, sigmas, rhos, return_dists=return_dists, bipartite=bipartite)
        capture(phase, neighbor_indices=ids, neighbor_distances=dists, sigma=sigmas, rho=rhos,
                directed_rows=out[0], directed_cols=out[1], directed_weights=out[2])
        return out

    def spectral(*args, **kwargs):
        z = prev_spectral(*args, **kwargs)
        stages["spectral_initialization"] = exact_digest(z)
        return z

    def optimize(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        d = bound.arguments
        phase = "fit" if not phases["fit"].get("optimizer_rng") else "transform"
        capture(phase, optimizer_init=d["head_embedding"], optimizer_tail=d["tail_embedding"],
                optimizer_head_ids=d["head"], optimizer_tail_ids=d["tail"],
                optimizer_edge_schedule=d["epochs_per_sample"], optimizer_rng=d["rng_state"])
        return prev_optimize(*args, **kwargs)

    def fit(self, *args, **kwargs):
        res = prev_fit(self, *args, **kwargs)
        g = self.graph_.tocsr(copy=True)
        g.sort_indices()
        for key, a in (("graph_indices", g.indices), ("graph_indptr", g.indptr),
                       ("graph_weights", g.data), ("training_embedding", self.embedding_)):
            stages[key] = exact_digest(a)
            previous[key] = hash_array(a)
        return res

    def factory(*args, **kwargs):
        return cls(*args, **kwargs, init="spectral", a=CURVE[0], b=CURVE[1])

    uu.smooth_knn_dist, uu.compute_membership_strengths = smooth, membership
    cls.fit, uu.spectral_layout, uu.optimize_layout_euclidean = fit, spectral, optimize
    umap.UMAP = factory
    try:
        emb, filt = model.embed(blocks, C, quiet)
    finally:
        uu.smooth_knn_dist, uu.compute_membership_strengths = prev_smooth, prev_compute
        cls.fit, uu.spectral_layout, uu.optimize_layout_euclidean = prev_fit, prev_spectral, prev_optimize
        umap.UMAP = cls
    for phase, items in phases.items():
        expected = 1 if phase == "fit" else len(blocks)
        if not items or any(len(x) != expected for x in items.values()):
            raise RuntimeError("missing diagnostic hook calls")
        stages[phase] = {k: roll(v) for k, v in items.items()}
    for key, val in (("embedding", np.vstack(emb)), ("smooth", np.vstack(filt))):
        stages[key], previous[key] = exact_digest(val), hash_array(val)
    return filt, stages, previous


def pde_prediction_details(pde, y, expected_fivefold):
    # Reproduce the unchanged classifier for both schemes; verify its fivefold
    # predictions against classify() before releasing any aggregate metrics.
    x = pde[:, -2:]
    details = {}
    for name, cv in (("fivefold", StratifiedKFold(5, shuffle=False)), ("loo", LeaveOneOut())):
        pred = np.full_like(y, -1)
        gamma = []
        for train, test in cv.split(x, y):
            svc = SVC(kernel=C["kernel"], C=C["cost"], gamma="scale").fit(x[train], y[train])
            gamma.append(svc._gamma)
            pred[test] = svc.predict(x[test])
        if name == "fivefold" and not np.array_equal(pred, expected_fivefold):
            raise RuntimeError("classifier shadow prediction differs from original")
        tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=(0, 1)).ravel())
        if tn + fp != 20 or tp + fn != 20:
            raise RuntimeError("classifier did not score the full balanced cohort")
        details[name] = {"prediction_hash": exact_digest(pred),
                         "gamma_hash": exact_digest(gamma),
                         "accuracy_percent": (tn + tp) * 2.5,
                         "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                         "sensitivity": tp / 20, "specificity": tn / 20}
    return details


def run_arm(arm, blocks, y, cbc):
    zs, stages, previous = mechanics(arm, blocks)
    pde, mesh, dx, solver = fit_surface_trace(zs)
    sc, split, pr = scores(cbc, pde, y)
    if split != SPLIT:
        raise RuntimeError("frozen classification folds did not match")
    for key, val in (("surface",mesh), ("dx",dx), ("pde_coefficients",pde),
                     ("pde_features",pde[:, -2:]), ("predictions",pr)):
        stages[key] = exact_digest(val)
        previous[("pde" if key == "pde_coefficients" else key)] = hash_array(val)
    details = pde_prediction_details(pde, y, pr.reshape(-1))
    if not np.isclose(details["fivefold"]["accuracy_percent"], sc["pde"]["mean"]) or not np.isclose(
            details["loo"]["accuracy_percent"], sc["pde"]["loo"]):
        raise RuntimeError("classifier shadow scores differ from original")
    return {"stages": stages, "solver": solver, "legacy_baseline_anchors": previous,
            "split": split, "classifier": details, "scores": sc}


def smoke():
    # Distinct fixed training and bipartite cases, including zeros and omitted neighbors.
    n = 12
    d = np.tile(np.arange(31, dtype=np.float32) / np.float32(8), (n, 1))
    d[:, 1:] += np.arange(n, dtype=np.float32).reshape(n, 1) / np.float32(32)
    ids = (np.arange(n, dtype=np.int32).reshape(n, 1) + np.arange(31, dtype=np.int32)) % 37
    ids[-1, -1] = -1
    qs = np.r_[np.linspace(-105, 0, 170, dtype=np.float32),
               np.float32([0, -1, -88, -90, -100, -103.97208, -104.0])]
    for z in qs:
        if rounded_exp_f32(z) != _reference_exp(z):
            raise RuntimeError("reference exponential mismatch")
    out = {}
    for local in (0.0, 1.0):
        a, b = uu.smooth_knn_dist(d, 31.0, local_connectivity=local)
        aa, bb = reference_calibration(d, 31.0, local_connectivity=local)
        if not np.array_equal(b, bb) or not np.allclose(a, aa, rtol=8e-6, atol=1e-7):
            raise RuntimeError("calibration smoke changed too far from native")
        for bipartite in (False, True):
            nr, nc, nw, nd = uu.compute_membership_strengths(ids, d, aa, bb, True, bipartite)
            r, c, w, rd = reference_membership(ids, d, aa, bb, True, bipartite)
            if not (np.array_equal(nr, r) and np.array_equal(nc, c) and np.array_equal(nd, rd)
                    and np.allclose(nw, w, rtol=2e-7, atol=0)):
                raise RuntimeError("membership smoke changed graph structure or too much weight")
    print("GRAPH_SMOKE_OK exponential, calibration, return_dists and bipartite", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--minimal", action="store_true", help="native and edge-only validation")
    p.add_argument("--private-dir", type=Path)
    p.add_argument("--summary-dir", type=Path)
    arg = p.parse_args()
    if importlib.metadata.version("umap-learn") != "0.5.7" or numba.get_num_threads() != 1:
        raise RuntimeError("requires pinned UMAP 0.5.7 and single-thread execution")
    if arg.smoke:
        smoke()
        return
    if not arg.private_dir or not arg.summary_dir:
        p.error("private and summary paths are required")
    arg.private_dir.mkdir(parents=True, exist_ok=True)
    arg.summary_dir.mkdir(parents=True, exist_ok=True)
    config.DATA = arg.private_dir / "fixed-data"
    config.DATA.mkdir(parents=True, exist_ok=True)
    model.lowpass = ceil_filter
    report = {"protocol": "matched-public-40-graph-v1", "settings": SETTINGS, "arms": {}}
    try:
        with (arg.private_dir / "graph-private.log").open("w", encoding="utf-8") as f:
            with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                b, y, manifest = public_data.public_regions(40, quiet)
                y = np.asarray(y, dtype=np.int64)
                if manifest["dataset_fingerprint"] != COHORT or len(y) != 40 or int(y.sum()) != 20:
                    raise RuntimeError("frozen balanced cohort did not match")
                cbc = ConnectivityMeasure(kind="correlation", vectorize=True).fit_transform(b)
                report["provenance"] = {"cohort": COHORT, "count": 40, "class_counts": [20,20],
                                        "pca": exact_digest(np.vstack(b)), "parcels":manifest.get("raw_parcels_sha256"),
                                        "filtered": exact_digest(np.vstack([model.lowpass(x,C) for x in b])),
                                        "lengths": exact_digest(np.asarray(list(map(len,b)), dtype=np.int64)),
                                        "labels": exact_digest(y)}
        for arm in (("native_graph", "edge_only") if arg.minimal else ARMS):
            print("GRAPH_ARM_START", arm, flush=True)
            with (arg.private_dir / "graph-private.log").open("a", encoding="utf-8") as f:
                with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                    first = run_arm(arm,b,y,cbc)
                    second = run_arm(arm,b,y,cbc)
            report["arms"][arm] = first
            first["repeat_matches"] = first == second
            print("GRAPH_ARM", arm, json.dumps({"repeat_matches":first["repeat_matches"],
                     "classifier": first["classifier"]}, allow_nan=False), flush=True)
    except Exception as exc:
        import traceback
        path = traceback.extract_tb(exc.__traceback__)
        print("GRAPH_DIAGNOSTIC", type(exc).__name__,
              [(Path(t.filename).name, t.lineno, t.name) for t in path[-6:]], flush=True)
        raise SystemExit(1)
    report["environment"] = {**environment(), "cpu": os.environ.get("AUDIT_CPU", environment()["cpu"])}
    report["runner"] = os.environ["AUDIT_RUNNER"]
    (arg.summary_dir/"summary.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    print("GRAPH_HOST_DONE", report["runner"], report["environment"]["cpu"], flush=True)


if __name__ == "__main__":
    main()
