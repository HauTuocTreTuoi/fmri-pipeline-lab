"""Public ADHD-40 forensic trace. Writes aggregate summaries, never coordinates."""
import os
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from nilearn.connectome import ConnectivityMeasure
import umap
import umap.umap_ as uu
import umap.layouts as layouts
import numba
import inspect
import hashlib
import struct
import importlib.metadata
import scipy.signal
from sklearn.metrics import confusion_matrix
from lab import config, public_data, model
from lab.repro_diagnostic import C, hash_array, environment, quiet, scores, fit_surface, pde_stats, splits

def exact_digest(value):
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise TypeError(f"unsupported trace dtype: {arr.dtype}")
    original_shape = arr.shape
    arr = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("<"), copy=False))
    header = json.dumps([arr.dtype.str, original_shape], separators=(",", ":")).encode()
    return hashlib.sha256(header + b"\0" + arr.tobytes()).hexdigest()

def kernel_trace(kernel, stage):
    signature = inspect.signature(kernel.py_func)
    rows = stage.setdefault("training_epochs", [])

    def observed(*args, **kwargs):
        state = signature.bind(*args, **kwargs).arguments
        names = ("head_embedding", "tail_embedding", "rng_state_per_sample",
                 "epoch_of_next_sample", "epoch_of_next_negative_sample")
        if not rows:
            stage["epoch_setup"] = {
                k: exact_digest(state[k]) for k in (*names, "head", "tail",
                    "epochs_per_sample", "epochs_per_negative_sample", "a", "b",
                    "gamma", "alpha", "move_other", "n_vertices", "densmap_flag")
            }
            stage["fit_arrays_alias"] = bool(np.shares_memory(
                state["head_embedding"], state["tail_embedding"]))
        result = kernel(*args, **kwargs)
        rows.append({"epoch": int(state["n"]),
                     **{k: exact_digest(state[k]) for k in names}})
        return result

    return observed

def fit_surface_trace(z):
    """Keep actual arrays in process; expose one aggregate hash per solver stage."""
    original_fit = model.independent_fit
    native_filter = scipy.signal.savgol_filter
    native_solve, native_lstsq = np.linalg.solve, np.linalg.lstsq
    rolls = {name: hashlib.sha256() for name in
             ("input_surface", "dx", "savgol", "solve_input", "solve_output",
              "lstsq_input", "lstsq_output", "coefficient_support")}
    def push(name, *values):
        for v in values:
            rolls[name].update(bytes.fromhex(exact_digest(v)))
    def savgol(*args, **kwargs):
        value = native_filter(*args, **kwargs)
        push("savgol", value)
        return value
    def solve(a, b, *args, **kwargs):
        push("solve_input", a, b)
        value = native_solve(a, b, *args, **kwargs)
        push("solve_output", value)
        return value
    def lstsq(a, b, *args, **kwargs):
        push("lstsq_input", a, b)
        value = native_lstsq(a, b, *args, **kwargs)
        push("lstsq_output", value[0])
        return value
    def fit(surface, dx):
        push("input_surface", surface)
        push("dx", dx)
        scipy.signal.savgol_filter = savgol
        np.linalg.solve, np.linalg.lstsq = solve, lstsq
        try:
            value = original_fit(surface, dx)
        finally:
            scipy.signal.savgol_filter = native_filter
            np.linalg.solve, np.linalg.lstsq = native_solve, native_lstsq
        push("coefficient_support", value != 0)
        return value
    model.independent_fit = fit
    try:
        result = fit_surface(z)
    finally:
        model.independent_fit = original_fit
    return (*result, {key: h.hexdigest() for key, h in rolls.items()})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-dir",type=Path,required=True)
    ap.add_argument("--summary-dir",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--profile", required=True, choices=(
        "native", "native_strict", "reference", "reference_strict"))
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="UMAP seed; evaluation folds stay fixed")
    ap.add_argument("--fft-rule", choices=("floor","ceil"), default="floor")
    ap.add_argument("--dataset", choices=("public","scans"), default="public")
    args=ap.parse_args()
    if args.fft_rule == "ceil":
        from lab.paper_replay import ceil_filter
        model.lowpass = ceil_filter
    if not 0 <= args.seed < 2**32:
        ap.error("seed must be in [0, 2**32)")
    C["seed"] = args.seed
    if importlib.metadata.version("umap-learn") != "0.5.7":
        raise RuntimeError("Trace hooks are specific to umap-learn 0.5.7")
    args.private_dir.mkdir(parents=True,exist_ok=True)
    args.summary_dir.mkdir(parents=True,exist_ok=True)
    if args.checkpoint:
        with np.load(args.checkpoint,allow_pickle=False) as data:
            parcels, lengths, y = data["parcels"], data["lengths"], data["y"]
        z=PCA(n_components=20,svd_solver="full").fit_transform(parcels).astype(np.float32)
        b=splits(z,lengths)
        manifest={"source":"locally cached verified public parcels"}
    elif args.dataset == "scans":
        config.DATA = args.private_dir/"nilearn-private"
        config.DATA.mkdir(parents=True, exist_ok=True)
        model.DATA = config.DATA
        print("Fetching official Nilearn scan subset; no substitute inputs", flush=True)
        b, y = model.public_scans(quiet)
        lengths = np.array(list(map(len, b)))
        if len(y) != 40 or int(np.sum(y)) != 20:
            raise RuntimeError("Expected balanced Nilearn ADHD-40 subset")
        manifest = {"source": "Nilearn fetch_adhd(n_subjects=40), reconstructed CanICA, independent PDE solver",
                    "dataset_fingerprint": exact_digest(np.vstack(b)),
                    "eligible_subjects": len(y)}
    else:
        config.DATA=args.private_dir/"fixed-data"
        config.DATA.mkdir(parents=True,exist_ok=True)
        b,y,manifest=public_data.public_regions(40,quiet)
        lengths=np.array(list(map(len,b)))
    provenance = {
        "source": manifest["source"],
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "raw_parcels": manifest.get("raw_parcels_sha256"),
        "signals": exact_digest(np.vstack(b)),
        "filtered": exact_digest(np.vstack([model.lowpass(x,C) for x in b])),
        "labels": exact_digest(np.asarray(y, dtype=np.int64)),
        "lengths": exact_digest(np.asarray(lengths, dtype=np.int64)),
        "subjects": len(y),
    }
    cbc=ConnectivityMeasure(kind="correlation",vectorize=True).fit_transform(b)
    out={"environment":environment(),"manifest":manifest,"input_provenance":provenance,"signals":hash_array(np.vstack(b)),
         "filtered":hash_array(np.vstack([model.lowpass(x,C) for x in b])),"labels":hash_array(y),"profiles":{}}
    orig=umap.UMAP
    origfit=orig.fit
    spec=uu.spectral_layout
    ab=uu.find_ab_params(1.0,C["distance"])
    # Full-precision fitted reference curve for spread=1 and min_dist=.1.
    a_fixed,b_fixed=1.5769434601962196,0.8950608779914887
    if C["distance"] != 0.1:
        raise RuntimeError("Reference curve is only for spread=1, min_dist=.1")
    out["curve_ieee754"] = {"native": [struct.pack(">d", v).hex() for v in ab],
        "reference": [struct.pack(">d", v).hex() for v in (a_fixed, b_fixed)]}
    out["settings"] = {**C, "fft_rule": args.fft_rule}
    out["native_curve"]=[float(v) for v in ab]
    out["fixed_curve"]=[a_fixed,b_fixed]
    original_optimize=uu.optimize_layout_euclidean
    native_epoch=layouts._nb_optimize_layout_euclidean_single_epoch
    native_rdist=layouts.rdist
    for init in (args.profile,):
        stage={}
        def factory(*a,**kw):
            return orig(*a,**kw,init="spectral",**({"a":a_fixed,"b":b_fixed} if init.startswith("reference") else {}))
        def capture_fit(self,*a,**kw):
            res=origfit(self,*a,**kw)
            g=self.graph_.tocsr(copy=True)
            g.sort_indices()
            stage.update(graph_indices=hash_array(g.indices),graph_indptr=hash_array(g.indptr),
                         graph_weights=hash_array(g.data),training_embedding=hash_array(self.embedding_))
            return res
        def capture_spectral(*a,**kw):
            val=spec(*a,**kw)
            stage["spectral_initialization"]=hash_array(val)
            return val
        def capture_optimize(*a,**kw):
            if "optimizer_input" not in stage:
                bound=inspect.signature(original_optimize).bind(*a,**kw)
                bound.apply_defaults()
                stage["optimizer_input"]={k:exact_digest(bound.arguments[k]) for k in
                  ("head_embedding","tail_embedding","head","tail","epochs_per_sample","rng_state",
                   "a","b","n_epochs","n_vertices","initial_alpha","gamma",
                   "negative_sample_rate","parallel","move_other","densmap")}
                if bound.arguments["parallel"]:
                    raise RuntimeError("This trace expects the serial optimizer")
                old = layouts._nb_optimize_layout_euclidean_single_epoch
                if not args.no_trace:
                    layouts._nb_optimize_layout_euclidean_single_epoch = kernel_trace(old, stage)
                try:
                    return original_optimize(*a, **kw)
                finally:
                    layouts._nb_optimize_layout_euclidean_single_epoch = old
            return original_optimize(*a,**kw)
        if init.endswith("_strict"):
            layouts.rdist=numba.njit("f4(f4[::1],f4[::1])",fastmath=False,locals={
                "result":numba.types.float32,"diff":numba.types.float32,
                "dim":numba.types.intp,"i":numba.types.intp})(native_rdist.py_func)
            layouts._nb_optimize_layout_euclidean_single_epoch=numba.njit(
                layouts._optimize_layout_euclidean_single_epoch,fastmath=False,parallel=False)
        uu.optimize_layout_euclidean=capture_optimize
        umap.UMAP=factory
        orig.fit=capture_fit
        uu.spectral_layout=capture_spectral
        try:
            e,z=model.embed(b,C,quiet)
        finally:
            umap.UMAP=orig
            orig.fit=origfit
            uu.spectral_layout=spec
            uu.optimize_layout_euclidean=original_optimize
            layouts.rdist=native_rdist
            layouts._nb_optimize_layout_euclidean_single_epoch=native_epoch
        pde, surface, dx, solver_hashes=fit_surface_trace(z)
        stage["solver"] = solver_hashes
        sc, split, pr=scores(cbc,pde,y)
        if not args.no_trace and not stage.get("training_epochs"):
            raise RuntimeError("No training epochs captured")
        stage.update(embedding=hash_array(np.vstack(e)),smooth=hash_array(np.vstack(z)),
                     surface=hash_array(surface),pde=hash_array(pde),predictions=hash_array(pr))
        pred = pr.reshape(-1)
        if pred.size != y.size:
            raise RuntimeError("Expected a single aligned PDE out-of-fold prediction per subject")
        tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
        out["profiles"][init]={"digests":stage,"scores":sc,"pde_stats":pde_stats(pde),"split":split,
            "pde_oof": {"tn":tn,"fp":fp,"fn":fn,"tp":tp,
                "sensitivity":tp/(tp+fn),"specificity":tn/(tn+fp)}}
        out["traced"] = not args.no_trace
        epochs = stage.get("training_epochs", [])
        summary = {k:v for k,v in stage.items() if k != "training_epochs"}
        print("TRACE_SUMMARY", json.dumps({"profile":init,"seed":args.seed,"fft_rule":args.fft_rule,"dataset":args.dataset,"environment":out["environment"],
            "curve_ieee754":out["curve_ieee754"],"split":split,"input_provenance":provenance,"hashes":summary,
            "scores":sc,"pde_oof":out["profiles"][init]["pde_oof"],"epochs":len(epochs)}), flush=True)
        (args.summary_dir/"optimizer-audit.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
