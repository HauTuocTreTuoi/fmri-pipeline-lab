"""Compare 2D reducers at the original fMRI/PDE boundary.

Public outputs contain aggregate measures and digests, never individual data.
The default experiment is transductive, intentionally matching the shared
embedding protocol in METHODS.md, not a new-participant validation.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile
import time

# Set before importing numerical libraries; record effective pools below.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import Isomap
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.svm import SVC

METHODS = ("umap", "spectral", "diffusion", "kernel_pca", "isomap", "pca")
CONTROL = "umap_native"

def digest(x, decimals=None):
    a = np.asarray(x)
    if decimals is not None:
        a = np.round(a.astype(np.float64), decimals)
        a[a == 0] = 0.
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()

def graph_digest(a, decimals=None):
    a = sparse.csr_matrix(a)
    a.sort_indices()
    return hashlib.sha256("".join((digest(a.indptr.astype("<i8")),
        digest(a.indices.astype("<i8")), digest(a.data.astype("<f8"), decimals))).encode()).hexdigest()

def orient(z):
    # Largest absolute coordinate is positive, ties resolved by input order.
    z = np.array(z, dtype=np.float64, copy=True)
    for j in range(z.shape[1]):
        if z[np.argmax(np.abs(z[:, j])), j] < 0:
            z[:, j] *= -1
    return z

def standardize(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 2 or not np.isfinite(z).all():
        raise ValueError("Expected finite two-coordinate embedding")
    sd = z.std(0)
    if np.any(sd <= 1e-14):
        raise ValueError("Degenerate embedding coordinate")
    return orient((z - z.mean(0)) / sd)

def graph_embedding(graph, diffusion=False):
    """Normalized Laplacian eigenmaps or anisotropic diffusion map (alpha=.5, t=1).
    
    Both use exactly the fitted UMAP affinity. A disconnected graph is
    reported as a failure rather than silently bridged or producing trivial
    component indicator coordinates. No stochastic layout optimization.
    """
    w = sparse.csr_matrix(graph, dtype=np.float64)
    w = ((w + w.T) * .5).tocsr()
    w.setdiag(0)
    w.eliminate_zeros()
    if np.any(w.data < 0) or not np.isfinite(w.data).all():
        raise ValueError("Invalid affinity")
    ncomp = connected_components(w, directed=False, return_labels=False)
    if ncomp != 1:
        raise ValueError(f"Affinity has {ncomp} disconnected components")
    q = np.asarray(w.sum(axis=1)).ravel()
    if np.any(q <= 0):
        raise ValueError("Zero degree")
    if diffusion:
        d = sparse.diags(q ** (-.5))
        w = d @ w @ d
    degree = np.asarray(w.sum(axis=1)).ravel()
    inv = degree ** (-.5)
    d = sparse.diags(inv)
    operator = (d @ w @ d).tocsr()
    # Fixed starting vector and deterministic orientation; eigenvalue gaps
    # are exposed because nearly repeated modes may rotate across libraries.
    v0 = np.random.default_rng(407).standard_normal(w.shape[0])
    if w.shape[0] <= 5:
        values, vectors = np.linalg.eigh(operator.toarray())
    else:
        values, vectors = eigsh(operator, k=4, which="LA", v0=v0, tol=1e-10,
                                 maxiter=max(5000, w.shape[0]))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    z = inv[:, None] * vectors[:, 1:3]
    if diffusion:
        z *= values[1:3]
    return orient(z), {"eigenvalues": values[:4].tolist(), "gap_1_2": float(values[1]-values[2]),
        "gap_2_3": float(values[2]-values[3]) if len(values)>3 else None,
        "connected_components": int(ncomp), "diffusion_alpha": .5 if diffusion else None,
        "diffusion_time": 1 if diffusion else None}

def landmark_indices(n, limit):
    # Fixed evenly spaced indices covering the canonical frame order, independent of labels.
    return np.linspace(0, n-1, min(n, limit), dtype=int)

def alternative(x, name, neighbors, landmarks, graph=None):
    if name in ("spectral", "diffusion"):
        if graph is None:
            raise ValueError("UMAP graph is unavailable")
        return graph_embedding(graph, name == "diffusion")
    if name == "pca":
        model = PCA(n_components=2, svd_solver="full")
        z = model.fit_transform(x.astype(np.float64))
        return orient(z), {"explained_variance_ratio": model.explained_variance_ratio_.tolist()}
    ix = landmark_indices(len(x), landmarks)
    xl = np.asarray(x[ix], dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if name == "kernel_pca":
        # Median-distance bandwidth, no labels. Bounded 2,048-frame dense solve.
        from scipy.spatial.distance import pdist
        distances = pdist(xl, metric="sqeuclidean")
        median = float(np.median(distances))
        if not np.isfinite(median) or median <= 0:
            raise ValueError("Degenerate landmark distances")
        gamma = 1. / (2. * median)
        model = KernelPCA(n_components=2, kernel="rbf", gamma=gamma, eigen_solver="dense",
                          n_jobs=1)
        details = {"gamma": gamma}
    elif name == "isomap":
        model = Isomap(n_components=2, n_neighbors=min(neighbors, len(xl)-1),
                       eigen_solver="dense", neighbors_algorithm="brute", n_jobs=1)
        details = {"landmark_neighbors": min(neighbors, len(xl)-1)}
    else:
        raise ValueError(f"Unknown reducer: {name}")
    # Explicit out-of-sample projection for both. Keep cross-kernel blocks small.
    reference = model.fit_transform(xl)
    z = np.concatenate([model.transform(x[i:i+512]) for i in range(0, len(x),512)])
    z[ix] = reference
    return orient(z), dict(details, landmarks=len(ix), approximation=len(ix)<len(x),
                           landmarks_digest=digest(ix.astype("<i8")))

def umap_fit(filtered, c):
    from umap import UMAP
    model = UMAP(n_neighbors=c["neighbors"], min_dist=c["distance"],
                 random_state=c["seed"], n_components=2, n_jobs=1)
    x = np.vstack(filtered)
    # Preserve the original model.embed branch exactly.
    if c["cohort"] == 40:
        model.fit(x)
        z = np.vstack([model.transform(b) for b in filtered])
    else:
        z = model.fit_transform(x)
    return z, model.graph_

def splits_for(y, repeats, shuffle, split_seed):
    splits = []
    h = hashlib.sha256()
    for r in range(repeats):
        seed = split_seed + r if shuffle else None
        cv = StratifiedKFold(5, shuffle=shuffle, random_state=seed)
        fold = list(cv.split(np.zeros(len(y)), y))
        for j, (_, test) in enumerate(fold):
            h.update(np.asarray([r,j,len(test),*test],dtype="<i4").tobytes())
        splits.append(fold)
    return splits,h.hexdigest()

def score_features(x, y, splits, cost):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    preds, scores, balanced, aucs = [], [], [], []
    for fold in splits:
        pred = np.empty(len(y), dtype=np.int8)
        accuracy, auc = [], []
        for train,test in fold:
            m = SVC(kernel="rbf", C=cost, gamma="scale").fit(x[train], y[train])
            pred[test] = m.predict(x[test])
            accuracy.append(float(np.mean(pred[test]==y[test])))
            auc.append(float(roc_auc_score(y[test],m.decision_function(x[test]))))
        scores.append(np.mean(accuracy))
        aucs.append(np.mean(auc))
        balanced.append(balanced_accuracy_score(y,pred))
        preds.append(pred)
    loo = np.empty(len(y), dtype=np.int8)
    for train,test in LeaveOneOut().split(x):
        loo[test] = SVC(kernel="rbf",C=cost,gamma="scale").fit(x[train],y[train]).predict(x[test])
    p = np.asarray(preds)
    return {"accuracy_pct":float(100*np.mean(scores)), "balanced_accuracy_pct":float(100*np.mean(balanced)),
            "mean_fold_auc":float(np.mean(aucs)), "loo_pct":float(100*np.mean(loo==y)),
            "split_accuracy_sd_pp":float(100*np.std(scores)), "prediction_digest":digest(p),
            "loo_prediction_digest":digest(loo)}, p

def load_data(source, cohort, update):
    from .model import synthetic
    from .config import discover
    if source == "demo":
        b,y=synthetic()
        return b,y,{"source":"synthetic software test only"},False
    if source == "public":
        from .public_data import public_regions
        b,y,manifest=public_regions(cohort,update)
        return b,y,manifest,False
    from .run import checkpoint
    ready=discover()
    with np.load(checkpoint(f"roi_{cohort}.npz"),allow_pickle=False) as d:
        b=[d[f"v{i}"] for i in range(cohort)]
        y=d["y"]
    return b,y,{"source":"verified archived ROI checkpoint"},ready["studyCode"]

def execute(args):
    from threadpoolctl import threadpool_info
    from .model import lowpass, surfaces
    from .config import DEFAULTS, validate
    from nilearn.connectome import ConnectivityMeasure
    if args.source=="demo" and args.cohort !=40:
        raise ValueError("Demo cohort is only 40 (synthetic)")
    repeats=args.repeats if args.repeats is not None else (200 if args.cohort==226 else 1)
    c=validate(dict(DEFAULTS,cohort=args.cohort,mode=args.source,selection="off",
                    repeats=repeats,shuffle=args.cohort==226 or repeats>1,
                    seed=args.seed,neighbors=args.neighbors,splitSeed=args.split_seed))
    def update(p,m):
        # Avoid participant identifiers or raw data in hosted logs.
        if p in (2,15): print(f"Input stage {p}%",flush=True)
    b,y,manifest,verified=load_data(args.source,args.cohort,update)
    y=np.asarray(y,dtype=np.int8).ravel()
    n=len(y)
    if len(b)!=n or set(y)!={0,1} or min(np.bincount(y))<5:
        raise ValueError("Invalid cohort labels")
    lengths=np.asarray([len(z) for z in b],dtype="<i8")
    filtered=[lowpass(z,c) for z in b]
    x=np.vstack(filtered)
    splits,split_hash=splits_for(y,repeats,c["shuffle"],args.split_seed)
    env={"os":platform.system(),"machine":platform.machine(),"python":platform.python_version(),
         "libraries":{p:importlib.metadata.version(p) for p in
             ("numpy","scipy","scikit-learn","umap-learn","numba","nilearn")},
         "threadpools":threadpool_info()}
    # Do not record library filesystem paths/usernames in public summaries.
    env["threadpools"]=[{k:v for k,v in item.items() if k in
        ("internal_api","version","architecture","num_threads","threading_layer")}
        for item in env["threadpools"]]
    result={"status":"running","source":args.source,"cohort_option":args.cohort,"participants":n,
            "adhd":int(y.sum()),"frames":int(len(x)),"dataset":manifest,"settings":c,
            "solver":"verified original" if verified else "independent",
            "input_digest":digest(np.vstack(b).astype("<f8")),
            "filtered_digest":digest(x.astype("<f8")),
            "filtered_rounded_digest_5dp":digest(x,5),
            "lengths_digest":digest(lengths),"split_digest":split_hash,
            "labels_digest":digest(y),"environment":env,"passes":[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def publish():
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(args.output)
    publish()
    cbc=ConnectivityMeasure(kind="correlation",vectorize=True).fit_transform(b)
    result["connectivity_baseline"],_=score_features(cbc,y,splits,c["cost"])
    first_preds={}
    for rep in range(args.passes):
        record={"pass":rep+1,"methods":{}}
        result["passes"].append(record)
        try:
            umap_start=time.perf_counter()
            z_umap,graph=umap_fit(filtered,c)
            record["graph_digest"]=graph_digest(graph)
            record["graph_rounded_digest_6dp"]=graph_digest(graph,6)
            umap_elapsed=time.perf_counter()-umap_start
            umap_error=None
        except Exception as exc:
            z_umap,graph=None,None
            umap_error=type(exc).__name__
        for method in (CONTROL,*METHODS):
            started=time.perf_counter()
            print(f"Pass {rep+1}: {method}",flush=True)
            try:
                if method in (CONTROL,"umap"):
                    if z_umap is None:
                        raise RuntimeError("UMAP fit failed: "+str(umap_error))
                    z,details=z_umap,{"legacy_projection":True,"shared_fit_seconds":umap_elapsed}
                else:
                    z,details=alternative(x,method,c["neighbors"],args.landmarks,graph)
                if method!=CONTROL:
                    z=standardize(z)
                # Legacy control retains native UMAP coordinates and native float type.
                smooth=[lowpass(a,c) for a in np.split(z,np.cumsum(lengths)[:-1])]
                with tempfile.TemporaryDirectory() as tmp:
                    pde,_=surfaces(smooth,n,verified,Path(tmp),lambda *_: None)
                pde=np.asarray(pde,dtype="<f8")
                if pde.shape!=(n,6):
                    raise ValueError("Expected six PDE features")
                scores,pred=score_features(pde[:,-2:],y,splits,c["cost"])
                entry={"status":"completed",**scores,"embedding_digest":digest(z),
                       "embedding_rounded_digest_5dp":digest(z,5),
                       "pde_digest":digest(pde),"pde_rounded_digest_6dp":digest(pde,6),
                       "zero_pde_pair_pct":float(100*np.mean(np.all(pde[:,-2:]==0,axis=1))),
                       "elapsed_seconds":time.perf_counter()-started,"details":details}
                if rep==0:
                    first_preds[method]=pred
                elif method in first_preds:
                    entry["same_host_prediction_agreement_pct"]=float(100*np.mean(pred==first_preds[method]))
                record["methods"][method]=entry
                print(f"{method}: {scores['accuracy_pct']:.2f}% accuracy, {scores['mean_fold_auc']:.3f} fold AUC",flush=True)
            except Exception as exc:
                # Safe status; no filename/subject ID in publicly visible logs.
                record["methods"][method]={"status":"failed","error_type":type(exc).__name__,
                    "error_detail": str(exc)[:120] if
                    type(exc) is ValueError and ("Affinity has " in str(exc) or "Degenerate" in str(exc)) else None}
                print(f"{method}: FAILED ({type(exc).__name__})",flush=True)
            publish()
    result["status"]="completed" if all(m["status"]=="completed" for p in result["passes"]
        for m in p["methods"].values()) else "partial"
    publish()
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",choices=["public","roi","demo"],default="public")
    parser.add_argument("--cohort",type=int,choices=[40,226],default=40)
    parser.add_argument("--repeats",type=int)
    parser.add_argument("--passes",type=int,choices=[1,2],default=1)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--split-seed",type=int,default=0)
    parser.add_argument("--neighbors",type=int,default=31)
    parser.add_argument("--landmarks",type=int,default=2048,choices=[512,1024,2048,4096])
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    r=execute(args)
    return int(r["status"]!="completed")

if __name__=="__main__":
    raise SystemExit(main())
