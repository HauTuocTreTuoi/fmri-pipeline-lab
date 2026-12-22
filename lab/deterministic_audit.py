"""Independent hosted reproducibility audit; only aggregate evidence leaves a runner.

Public ADHD-200 derivatives, not the private CanICA study archive. The strict
profile is intentionally fixed to the default model configuration. The launcher
sets import-time numerical variables in fresh child processes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

REFERENCE = (float.fromhex("0x1.93b2910d2f103p+0"),
             float.fromhex("0x1.ca456b5dce133p-1"))
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
STAGES = ("cohort", "parcels", "labels", "pca", "connectivity", "filtered",
          "curve", "graph_indices", "graph_indptr", "graph_weights",
          "training_embedding", "embedding", "smoothed", "xgb_surfaces",
          "pde_coefficients", "pde_rounded_10dp", "splits",
          "all_cv_predictions", "pde_cv_predictions", "selected_cv_predictions",
          "all_loo_predictions", "pde_loo_predictions")


def progress(percent, message):
    print(f"{percent:3d}% {message}", flush=True)


def dg(value):
    import numpy as np
    a = np.asarray(value)
    if a.dtype.kind not in "biuf":
        raise TypeError("Only numeric arrays can be fingerprinted")
    a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
    header = json.dumps([a.dtype.str, list(a.shape)], separators=(",", ":")).encode()
    return hashlib.sha256(header + b"\0" + a.tobytes()).hexdigest()


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.partition(":")[0].strip() == "model name":
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def child_env(strict):
    env = os.environ.copy()
    for key in ("OPENBLAS_CORETYPE", "NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES",
                "NPY_DISABLE_CPU_FEATURES"):
        env.pop(key, None)
    env.update({k: "1" for k in THREADS})
    env["PYTHONHASHSEED"] = "0"
    if strict:
        # Query the exact features compiled into the pinned NumPy wheel in a
        # separate clean process. Disable dispatchable features, not baseline.
        dispatch = subprocess.check_output(
            [sys.executable, "-c",
             "from numpy.core._multiarray_umath import __cpu_dispatch__; print(','.join(__cpu_dispatch__))"],
            env=env, text=True).strip()
        env.update(OPENBLAS_CORETYPE="HASWELL", NUMBA_CPU_NAME="generic",
                   NPY_DISABLE_CPU_FEATURES=dispatch)
    return env


def environment(strict):
    import importlib.metadata as md
    from threadpoolctl import threadpool_info
    from numpy.core._multiarray_umath import __cpu_features__, __cpu_dispatch__
    from numba import config
    import numpy as np
    import scipy.linalg
    tables = [{k: x.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
              for x in threadpool_info()]
    active = [k for k in __cpu_dispatch__ if __cpu_features__.get(k, False)]
    if strict:
        blas = [x for x in tables if x["internal_api"] == "openblas"]
        if not blas or any(str(x["architecture"]).lower() != "haswell" or
                           x["num_threads"] != 1 for x in blas):
            raise RuntimeError(f"Reference OpenBLAS target not active: {blas}")
        if config.CPU_NAME != "generic":
            raise RuntimeError("Generic Numba CPU target is not active")
        if active:
            raise RuntimeError(f"NumPy optional dispatch features still active: {active}")
    return {"cpu": cpu_name(), "platform": platform.platform(),
            "python": platform.python_version(), "machine": platform.machine(),
            "libraries": {p: md.version(p) for p in ("numpy", "scipy",
                "nilearn", "scikit-learn", "umap-learn", "numba", "xgboost-cpu",
                "llvmlite", "pynndescent", "threadpoolctl")},
            "threadpools": tables, "numba_target": config.CPU_NAME,
            "numpy_dispatchable_active": active,
            "numpy_disable_requested": os.environ.get("NPY_DISABLE_CPU_FEATURES")}


def prepare(cohort, root):
    import numpy as np
    from sklearn.decomposition import PCA
    from lab.public_data import public_regions
    original = PCA.fit_transform
    captured = []
    def capture(self, array, *args, **kwargs):
        captured.append(np.asarray(array))
        return original(self, array, *args, **kwargs)
    PCA.fit_transform = capture
    try:
        blocks, y, manifest = public_regions(cohort, progress)
    finally:
        PCA.fit_transform = original
    if len(captured) != 1 or captured[0].shape[1] != 100:
        raise RuntimeError("Unexpected public parcel extraction")
    np.savez(root / "parcels.npz", parcels=captured[0], y=y,
             lengths=np.array(list(map(len, blocks)), dtype=np.int64))
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print("Prepared public cohort:", len(y), "manifest:", manifest["dataset_fingerprint"],
          "parcel hash:", dg(captured[0]), flush=True)


def calculate(cohort, root, out, profile, *, environment_check=None, fixed_curve=False):
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.model_selection import LeaveOneOut
    from sklearn.svm import SVC
    from nilearn.connectome import ConnectivityMeasure
    from lab.config import DEFAULTS
    from lab.model import embed, surfaces
    from lab.evaluate import classify
    strict = profile == "strict"
    c = dict(DEFAULTS, cohort=cohort, mode="public")
    started = time.monotonic()
    metadata = environment(strict) if environment_check is None else environment_check()
    with np.load(root / "parcels.npz", allow_pickle=False) as saved:
        parcels, y, lengths = (saved[k] for k in ("parcels", "y", "lengths"))
    y = y.astype(int)
    manifest = json.loads((root / "manifest.json").read_text())
    n = len(y)
    hashes = {"cohort": manifest["dataset_fingerprint"], "parcels": dg(parcels),
              "labels": dg(y)}
    z = PCA(n_components=20, svd_solver="full").fit_transform(parcels).astype(np.float32)
    hashes["pca"] = dg(z)
    b = np.split(z, np.cumsum(lengths)[:-1])
    cbc = ConnectivityMeasure(kind="correlation", vectorize=True).fit_transform(b)
    hashes["connectivity"] = dg(cbc)
    def observe(key, value):
        hashes[key] = dg(value)
    emb, smoothed = embed(b, c, progress, curve=REFERENCE if (strict or fixed_curve) else None,
                          observe=observe)
    hashes["embedding"], hashes["smoothed"] = dg(np.vstack(emb)), dg(np.vstack(smoothed))
    rolling = hashlib.sha256()
    def observe_surface(surface, dx):
        rolling.update(bytes.fromhex(dg(surface)))
        rolling.update(bytes.fromhex(dg(np.asarray([dx], dtype=np.float64))))
    pde, _ = surfaces(smoothed, n, False, root, progress, observe=observe_surface)
    hashes["xgb_surfaces"] = rolling.hexdigest()
    assert cbc.shape == (n, 210) and pde.shape == (n, 6)
    assert np.isfinite(pde).all() and np.isfinite(cbc).all()
    hashes["pde_coefficients"] = dg(pde)
    rounded = np.round(pde, 10)
    rounded[rounded == 0] = 0.0
    hashes["pde_rounded_10dp"] = dg(rounded)
    result = classify(cbc, pde, y, c, progress)
    hashes["splits"] = result["splitDigest"]
    metrics = {}
    for key, data in result["branches"].items():
        hashes[key + "_cv_predictions"] = dg(np.asarray(data["predictions"], dtype=np.int8))
        metrics[key] = {k: data[k] for k in ("mean", "balancedMean", "loo")}
    for key, data in (("all", cbc), ("pde", pde[:, -2:])):
        pred = np.zeros(n, dtype=np.int8)
        for tr, te in LeaveOneOut().split(data):
            pred[te] = SVC(kernel=c["kernel"], C=c["cost"], gamma="scale").fit(
                data[tr], y[tr]).predict(data[te])
        assert abs(float(np.mean(pred == y) * 100) - metrics[key]["loo"]) < 1e-10
        hashes[key + "_loo_predictions"] = dg(pred)
    report = {"protocol": "strict-x64-arithmetic-v1", "replica": os.environ.get("AUDIT_REPLICA"),
              "cohort_option": cohort, "subjects": n, "frames": int(lengths.sum()),
              "class_counts": np.bincount(y, minlength=2).tolist(),
              "profile": profile, "environment": metadata, "settings": c,
              "hashes": hashes, "scores": metrics,
              "zero_pde_pairs": int(np.all(pde[:, -2:] == 0, axis=1).sum()),
              "elapsed_seconds": round(time.monotonic() - started, 2),
              "privacy": "aggregate hashes and metrics only; no participant records"}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cohort}-{profile}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DETERMINISTIC_AUDIT " + json.dumps(report, separators=(",", ":")), flush=True)


def launch(args):
    root = args.private_dir.resolve() / str(args.cohort)
    root.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, "-u", "-m", "lab.deterministic_audit",
            "--cohort", str(args.cohort), "--private-dir", str(root),
            "--summary-dir", str(args.summary_dir.resolve())]
    if platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("This reference is restricted to compatible x86-64 runners")
    if " avx2 " not in (" " + Path("/proc/cpuinfo").read_text().replace("\n", " ") + " "):
        raise RuntimeError("Haswell requires AVX2-capable hardware")
    strict = child_env(True)
    subprocess.run(base + ["--mode", "prepare"], env=strict, check=True)
    subprocess.run(base + ["--mode", "calculate", "--profile", "strict"],
                   env=strict, check=True)
    if not args.strict_only:
        subprocess.run(base + ["--mode", "calculate", "--profile", "native"],
                       env=child_env(False), check=True)


def compare(root, output):
    reports = [json.loads(p.read_text()) for p in root.rglob("*.json")]
    reports = [r for r in reports if r.get("protocol") == "strict-x64-arithmetic-v1"]
    result = {}
    for cohort in (40, 226):
        for profile in ("strict", "native"):
            rs = sorted([r for r in reports if r["cohort_option"] == cohort and r["profile"] == profile],
                        key=lambda r: str(r["replica"]))
            if not rs:
                continue
            cpu_types = sorted(set(r["environment"]["cpu"] for r in rs))
            matches = {k: len(set(r["hashes"][k] for r in rs)) == 1 for k in STAGES}
            # Rounded coefficients are an approximate equality check, not an exact array match.
            same_prediction_hashes = all(matches[k] for k in STAGES if k.endswith("_predictions"))
            exact = all(matches[k] for k in STAGES if k != "pde_rounded_10dp")
            entry = {"runs": len(rs), "distinct_cpu_models": cpu_types, "stage_matches": matches,
                     "exact_all_stages": exact, "same_prediction_hashes": same_prediction_hashes,
                     "cross_cpu_test": len(cpu_types) > 1,
                     "rows": [{"replica": r["replica"], "cpu": r["environment"]["cpu"],
                               "subjects": r["subjects"], "scores": r["scores"],
                               "zero_pde_pairs": r["zero_pde_pairs"]} for r in rs]}
            result[f"{cohort}-{profile}"] = entry
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(result, indent=2))
    print("DETERMINISTIC_COMPARISON " + json.dumps(result, separators=(",", ":")))
    lines = ["# Deterministic arithmetic audit", "",
             "Public derivative experiments; not the archived CanICA cohort.",
             "Exact equality means equal stage SHA-256 fingerprints. Rounded coefficients are only approximate checks.", ""]
    for key, r in result.items():
        lines += [f"## {key}", f"Completed runs: {r['runs']}; distinct CPU models: {len(r['distinct_cpu_models'])}.",
                  f"Cross-CPU test: {r['cross_cpu_test']}; all exact stages match: {r['exact_all_stages']}; prediction hashes match: {r['same_prediction_hashes']}.",
                  "", "| CPU | n | PDE CV | balanced | PDE LOO |", "|---|---:|---:|---:|---:|"]
        for row in r["rows"]:
            p = row["scores"]["pde"]
            lines.append(f"| {row['cpu']} | {row['subjects']} | {p['mean']:.2f}% | {p['balancedMean']:.2f}% | {p['loo']:.2f}% |")
        lines += ["", "| Stage | Exact match among available runs |", "|---|---|"]
        lines += [f"| {k} | {'yes' if v else 'no'} |" for k, v in r["stage_matches"].items()]
        lines += [""]
    (output / "comparison.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("launch", "prepare", "calculate", "compare"), default="launch")
    ap.add_argument("--cohort", type=int, choices=(40, 226), default=40)
    ap.add_argument("--profile", choices=("strict", "native"), default="strict")
    ap.add_argument("--private-dir", type=Path, default=Path("private-audit"))
    ap.add_argument("--summary-dir", type=Path, default=Path("audit-results"))
    ap.add_argument("--strict-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "launch":
        launch(args)
    elif args.mode == "prepare":
        prepare(args.cohort, args.private_dir)
    elif args.mode == "calculate":
        calculate(args.cohort, args.private_dir, args.summary_dir, args.profile)
    else:
        compare(args.private_dir, args.summary_dir)


if __name__ == "__main__":
    main()
