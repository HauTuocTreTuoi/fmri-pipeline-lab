"""Controlled real-40 audit. Only aggregate diagnostics leave the ephemeral runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import contextlib
import sys
import importlib.metadata

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from sklearn.decomposition import PCA
from nilearn.connectome import ConnectivityMeasure
from threadpoolctl import threadpool_info
from . import config, model, public_data
from .evaluate import classify

C = config.validate(dict(mode="public", cohort=40, selection="within", folds=5,
                         repeats=1, seed=42, splitSeed=0, shuffle=False, neighbors=31))
def hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()

def metrics(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    d = a - b
    return {"identical": bool(np.array_equal(a, b)), "max_abs": float(np.max(np.abs(d))),
            "relative_l2": float(np.linalg.norm(d.ravel()) / max(np.linalg.norm(a.ravel()), 1e-30))}

def splits(flat, lengths):
    return list(np.split(flat, np.cumsum(lengths)[:-1]))

def fit_surface(zs):
    grid_orig = model.grid
    ss, dxx = [], []
    def grid_capture(z):
        s, dx = grid_orig(z)
        ss.append(s)
        dxx.append(dx)
        return s, dx
    model.grid = grid_capture
    try:
        pde, _ = model.surfaces(zs, len(zs), False, Path("."), quiet)
    finally:
        model.grid = grid_orig
    return pde, np.concatenate([s.ravel() for s in ss]), np.array(dxx)

def quiet(*args):
    pass

def scores(cbc, pde, y):
    result = classify(cbc, pde, y, C, quiet)
    return {k: {m:v[m] for m in ("mean","balancedMean","loo")} for k,v in result["branches"].items()}, result["splitDigest"], np.asarray(result["branches"]["pde"]["predictions"])

def pde_stats(pde):
    pair = pde[:, -2:]
    return {"zero_pair_rows": int(np.sum(np.all(pair == 0, axis=1))),
            "distinct_pair_rows": int(len(np.unique(pair, axis=0))),
            "nonzero_counts_each_term": np.count_nonzero(pde, axis=0).tolist(),
            "pair_std": np.std(pair, axis=0).tolist()}

def environment():
    cpu = os.environ.get("AUDIT_CPU", "unknown")
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), cpu)
    xgb = "xgboost-cpu" if sys.platform == "linux" and platform.machine() == "x86_64" else "xgboost"
    return {"cpu": cpu, "python": platform.python_version(), "platform": platform.platform(),
            "blas_requested":os.environ.get("OPENBLAS_CORETYPE"), "numba_cpu_requested":os.environ.get("NUMBA_CPU_NAME"),
            "libraries": {p:importlib.metadata.version(p) for p in ("numpy","scipy","scikit-learn","nilearn","umap-learn","numba","llvmlite","pynndescent",xgb)},
            "threadpools": [{k:r.get(k) for k in ("internal_api","version","architecture","num_threads")} for r in threadpool_info()]}

def full(profile, root):
    # Native and fixed-BLAS have independent parcel caches, so the upstream detrending is tested.
    # The strict profile shares the fixed-BLAS cache; only Numba's target changes.
    config.DATA = root / ("native-data" if profile=="native" else "fixed-data")
    config.DATA.mkdir(parents=True, exist_ok=True)
    orig = PCA.fit_transform
    capture = {}
    def capture_pca(self, x, *args, **kwargs):
        if self.n_components == 20 and x.shape[1] == 100:
            capture["parcels"] = x.copy()
        return orig(self, x, *args, **kwargs)
    PCA.fit_transform = capture_pca
    try:
        b, y, manifest = public_data.public_regions(40, quiet)
    finally:
        PCA.fit_transform = orig
    assert "parcels" in capture and len(y)==40 and sum(y)==20
    lengths = np.array(list(map(len,b)))
    cbc = ConnectivityMeasure(kind="correlation", vectorize=True).fit_transform(b)
    filtered = np.vstack([model.lowpass(x,C) for x in b])
    e, z = model.embed(b,C,quiet)
    pde, surface, dx = fit_surface(z)
    sc, sd, predictions = scores(cbc,pde,y)
    arrays = dict(parcels=capture["parcels"], pca=np.vstack(b), connectivity=cbc, fft=filtered,
                  umap=np.vstack(e), smooth=np.vstack(z), surface=surface, dx=dx,
                  pde=pde, predictions=predictions, lengths=lengths, y=y)
    return arrays, {"manifest":manifest, "fold_digest":sd, "scores":sc, "pde_stats":pde_stats(pde),
                   "digests":{k:hash_array(a) for k,a in arrays.items()},
                   "environment":environment()}

def replay(old, new):
    # Replace one stage's input by the exact native checkpoint, then compute under the current profile.
    b = splits(old["pca"], old["lengths"])
    e,z = model.embed(b,C,quiet)
    p_from_pca, s_from_pca, _ = fit_surface(z)
    s_pca, _, pr_pca = scores(old["connectivity"],p_from_pca,old["y"])
    p_from_umap, s_from_umap, _ = fit_surface(splits(old["smooth"],old["lengths"]))
    s_umap, _, pr_umap = scores(old["connectivity"],p_from_umap,old["y"])
    shapes = old["lengths"]**2
    input_surfaces = splits(old["surface"], shapes)
    p_from_surface = np.asarray([model.independent_fit(s.reshape(int(n),int(n)),float(dx))
                                for s,n,dx in zip(input_surfaces,old["lengths"],old["dx"])])
    s_surface, _, pr_surface = scores(old["connectivity"],p_from_surface,old["y"])
    s_pde, _, pr_pde = scores(old["connectivity"],old["pde"],old["y"])
    return {
       "frozen_pca":{"umap_vs_native":metrics(old["umap"],np.vstack(e)),
                     "smoothed_vs_native":metrics(old["smooth"],np.vstack(z)),
                     "surface_vs_native":metrics(old["surface"],s_from_pca),
                     "pde_vs_native":metrics(old["pde"],p_from_pca), "scores":s_pca,
                     "pde_prediction_agreement":float(np.mean(old["predictions"]==pr_pca))},
       "frozen_umap":{"surface_vs_native":metrics(old["surface"],s_from_umap),
                      "pde_vs_native":metrics(old["pde"],p_from_umap),"scores":s_umap,
                      "pde_prediction_agreement":float(np.mean(old["predictions"]==pr_umap))},
       "frozen_surface":{"pde_vs_native":metrics(old["pde"],p_from_surface),"scores":s_surface,
                         "pde_prediction_agreement":float(np.mean(old["predictions"]==pr_surface))},
       "frozen_pde":{"scores":s_pde,"pde_prediction_agreement":float(np.mean(old["predictions"]==pr_pde))}
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("profile", choices=["native","blas","strict"])
    p.add_argument("--private-dir", type=Path, required=True)
    p.add_argument("--summary-dir", type=Path, required=True)
    args=p.parse_args()
    root=args.private_dir
    root.mkdir(parents=True,exist_ok=True)
    args.summary_dir.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    print("STARTING PROFILE",args.profile,flush=True)
    # Raw remote paths and per-subject data never appear in publicly shared outputs.
    with (root / (args.profile+".private.log")).open("w") as f:
        try:
            with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                arr, out = full(args.profile,root)
                if args.profile=="native":
                    np.savez_compressed(root/"native.npz",**arr)
                else:
                    with np.load(root/"native.npz",allow_pickle=False) as checkpoint:
                        old={k:checkpoint[k] for k in checkpoint.files}
                    assert np.array_equal(arr["y"],old["y"]) and np.array_equal(arr["lengths"],old["lengths"])
                    out["against_native"]={k:metrics(old[k], arr[k]) for k in arr if k not in ("y","lengths")}
                    if args.profile=="strict":
                        out["replay"]=replay(old,arr)
        except Exception as exc:
            import traceback
            trace=traceback.extract_tb(exc.__traceback__)
            print("DIAGNOSTIC",type(exc).__name__,[(Path(t.filename).name,t.lineno,t.name) for t in trace[-5:]],flush=True)
            raise SystemExit(1)
    out.update(profile=args.profile, seconds=round(time.monotonic()-start,2), settings=C)
    (args.summary_dir/(args.profile+".json")).write_text(json.dumps(out,allow_nan=False,indent=2))
    print("AUDIT_JSON",json.dumps(out,allow_nan=False),flush=True)

if __name__=="__main__":
    main()
