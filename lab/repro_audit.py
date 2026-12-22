"""Controlled numerical audit of the public ADHD-40 pipeline. Aggregate reports only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
PROFILES = {
    "native": {},
    "native-repeat": {},
    "blas-haswell": {"OPENBLAS_CORETYPE": "Haswell"},
    "numba-generic": {"NUMBA_CPU_NAME": "generic"},
    "both": {"OPENBLAS_CORETYPE": "Haswell", "NUMBA_CPU_NAME": "generic"},
}

def quiet(*args):
    pass

def prepare(root):
    import numpy as np
    from sklearn.decomposition import PCA
    from lab.public_data import public_regions
    orig = PCA.fit_transform
    def capture(self, x, *args, **kwargs):
        np.save(root / "parcels.npy", x, allow_pickle=False)
        return orig(self, x, *args, **kwargs)
    PCA.fit_transform = capture
    try:
        b, y, manifest = public_regions(40, quiet)
    finally:
        PCA.fit_transform = orig
    np.savez(root / "fixed.npz", signals=np.vstack(b), lengths=list(map(len, b)), y=y)
    (root / "manifest.json").write_text(json.dumps(manifest))
    print("Prepared dataset:", manifest["dataset_fingerprint"], flush=True)

def experiment(root, profile):
    import numpy as np
    from scipy.spatial.distance import pdist
    from sklearn.decomposition import PCA
    from nilearn.connectome import ConnectivityMeasure
    from sklearn.model_selection import LeaveOneOut
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_info
    from lab.config import validate
    from lab import model
    from lab.evaluate import classify
    import platform
    import numba

    fixed = np.load(root / "fixed.npz", allow_pickle=False)
    b = list(np.split(fixed["signals"], np.cumsum(fixed["lengths"])[:-1]))
    y = fixed["y"]
    c = validate({"mode": "public"})
    folder = root / profile
    folder.mkdir()
    baseline = root / "native"
    stages = {}
    def stage(name, a):
        a = np.asarray(a)
        np.save(folder / (name + ".npy"), a, allow_pickle=False)
        data = np.ascontiguousarray(a, dtype="<f8")
        rec = {"sha256": hashlib.sha256(data.tobytes()).hexdigest(),
               "shape": list(a.shape), "nonzero": int(np.count_nonzero(a))}
        if profile != "native":
            ref = np.load(baseline / (name + ".npy"), allow_pickle=False)
            if ref.shape == a.shape:
                d = np.asarray(a, dtype=float) - np.asarray(ref, dtype=float)
                rec.update(exact=bool(np.array_equal(a, ref)),
                           max_abs=float(np.max(np.abs(d), initial=0)),
                           relative_l2=float(np.linalg.norm(d.ravel()) / max(1e-30, np.linalg.norm(ref.ravel()))),
                           changed=int(np.count_nonzero(d)))
        stages[name] = rec
        return a

    stage("fixed_signals", np.vstack(b))
    parcels = np.load(root / "parcels.npy", allow_pickle=False)
    stage("pca_from_fixed_parcels", PCA(n_components=20, svd_solver="full").fit_transform(parcels).astype(np.float32))
    cbc = stage("connectivity", ConnectivityMeasure(kind="correlation", vectorize=True).fit_transform(b))
    stage("filtered", np.vstack([model.lowpass(x, c) for x in b]))

    # Observe the actual UMAP graph without changing the computation.
    from umap import UMAP
    orig_fit = UMAP.fit
    def capture(self, *args, **kwargs):
        result = orig_fit(self, *args, **kwargs)
        g = self.graph_.tocsr()
        stage("umap_graph_indptr", g.indptr)
        stage("umap_graph_indices", g.indices)
        stage("umap_graph_weights", g.data)
        return result
    UMAP.fit = capture
    try:
        embedding, smoothed = model.embed(b, c, quiet)
    finally:
        UMAP.fit = orig_fit
    stage("embedding", np.vstack(embedding))
    stage("smoothed", np.vstack(smoothed))
    # Distances are invariant to translation, rotation and reflection.
    stage("embedding_distances", np.concatenate([pdist(x) for x in embedding]))

    def grid_and_pde(zs, prefix, replay_grid=False):
        grids, dxs, coefficients = [], [], []
        for z in zs:
            grid, dx = model.grid(z)
            grids.append(grid)
            dxs.append(dx)
            coefficients.append(model.independent_fit(grid, dx))
        stage(prefix + "_grid", np.concatenate([g.ravel() for g in grids]))
        stage(prefix + "_dx", dxs)
        return stage(prefix + "_pde", coefficients)

    pde = grid_and_pde(smoothed, "chain")
    # Freeze UMAP output to isolate XGBoost and the PDE solver.
    ref_smoothed = np.load(baseline / "smoothed.npy", allow_pickle=False)
    fixed_z = list(np.split(ref_smoothed, np.cumsum(fixed["lengths"])[:-1]))
    fixed_pde = grid_and_pde(fixed_z, "fixed_embedding")
    # Freeze XGBoost output and its grid spacing to isolate PDE estimation.
    base_grid = np.load(baseline / "fixed_embedding_grid.npy", allow_pickle=False)
    base_dx = np.load(baseline / "fixed_embedding_dx.npy", allow_pickle=False)
    grids = np.split(base_grid, np.cumsum(fixed["lengths"] ** 2)[:-1])
    fixed_grid_pde = stage("fixed_grid_pde", [model.independent_fit(g.reshape(n, n), dx)
                          for g, n, dx in zip(grids, fixed["lengths"], base_dx)])

    def scores(a, label):
        out = classify(cbc, a, y, c, quiet)
        result = {k: {m: v[m] for m in ("mean", "balancedMean", "loo")} for k, v in out["branches"].items()}
        # Check if LOO simply predicts the training majority (all incorrect in balanced cohort).
        x = a[:, -2:]
        pred = np.zeros(len(y), dtype=int)
        for train, test in LeaveOneOut().split(x):
            pred[test] = SVC(kernel=c["kernel"], C=c["cost"], gamma="scale").fit(x[train], y[train]).predict(x[test])
        result["loo_diagnostics"] = {"predicted_ones": int(pred.sum()),
          "opposite_label_count": int(np.sum(pred != y)),
          "unique_pde_rows": int(len(np.unique(x, axis=0))),
          "zero_pde_rows": int(np.sum(np.all(x == 0, axis=1)))}
        stage(label + "_cv_predictions", np.array(out["branches"]["pde"]["predictions"]))
        stage(label + "_loo_predictions", pred)
        return result
    report = {"profile": profile, "cpu": platform.processor(),
              "numba_target": numba.config.CPU_NAME, "threadpools": threadpool_info(),
              "stages": stages, "scores": {
                  "chain": scores(pde, "chain"),
                  "fixed_embedding": scores(fixed_pde, "fixed_embedding"),
                  "fixed_grid": scores(fixed_grid_pde, "fixed_grid"),
                  "fixed_coefficients": scores(np.load(baseline / "chain_pde.npy", allow_pickle=False), "fixed_coefficients")}}
    (folder / "aggregate.json").write_text(json.dumps(report, allow_nan=False))
    print("RESULT", json.dumps(report, allow_nan=False), flush=True)

def parent():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="diagnostic-results")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    args = parser.parse_args()
    if args.profiles[0] != "native":
        raise ValueError("Native baseline must be first")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    base_env = os.environ.copy()
    for k in THREADS:
        base_env[k] = "1"
    for k in ("OPENBLAS_CORETYPE", "NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES"):
        base_env.pop(k, None)
    base_env["PYTHONHASHSEED"] = "0"
    with tempfile.TemporaryDirectory(prefix="fmri-audit-") as tmp:
        root = Path(tmp)
        command = [sys.executable, "-m", "lab.repro_audit"]
        subprocess.run(command + ["prepare", tmp], env=base_env, check=True)
        reports = []
        for profile in args.profiles:
            print("Running", profile, flush=True)
            subprocess.run(command + ["experiment", tmp, profile], env={**base_env, **PROFILES[profile]}, check=True)
            reports.append(json.loads((root / profile / "aggregate.json").read_text()))
            (output / "aggregate.json").write_text(json.dumps({"manifest": json.loads((root / "manifest.json").read_text()), "reports": reports}, indent=2))
        lines = ["# Numerical reproducibility audit", "", "All profiles use the same saved signals and labels. Only aggregate diagnostics are published.", "",
                 "| Profile | PDE CV | PDE LOO | Fixed embedding CV | Fixed grid CV | Fixed coefficients CV |",
                 "|---|---:|---:|---:|---:|---:|"]
        for r in reports:
            s = r["scores"]
            lines.append("| " + r["profile"] + " | " + " | ".join(str(v) for v in
                [s["chain"]["pde"]["mean"], s["chain"]["pde"]["loo"], s["fixed_embedding"]["pde"]["mean"],
                 s["fixed_grid"]["pde"]["mean"], s["fixed_coefficients"]["pde"]["mean"]]) + " |")
        lines += ["", "## First differences (relative to native)", ""]
        for r in reports[1:]:
            bad = [k for k,v in r["stages"].items() if v.get("exact") is False]
            lines.append("- " + r["profile"] + ": " + (", ".join(bad) if bad else "all stages match exactly"))
        (output / "summary.md").write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "experiment":
        experiment(Path(sys.argv[2]), sys.argv[3])
    else:
        parent()
