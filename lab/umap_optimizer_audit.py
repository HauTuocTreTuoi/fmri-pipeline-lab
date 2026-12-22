"""Compare UMAP initialization modes, with identical preprocessed real data."""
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
from lab import config, public_data, model
from lab.repro_diagnostic import C, hash_array, environment, quiet, scores, fit_surface, pde_stats, splits

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-dir",type=Path,required=True)
    ap.add_argument("--summary-dir",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path)
    args=ap.parse_args()
    args.private_dir.mkdir(parents=True,exist_ok=True)
    args.summary_dir.mkdir(parents=True,exist_ok=True)
    if args.checkpoint:
        with np.load(args.checkpoint,allow_pickle=False) as data:
            parcels, lengths, y = data["parcels"], data["lengths"], data["y"]
        z=PCA(n_components=20,svd_solver="full").fit_transform(parcels).astype(np.float32)
        b=splits(z,lengths)
        manifest={"source":"locally cached verified public parcels"}
    else:
        config.DATA=args.private_dir/"fixed-data"
        config.DATA.mkdir(parents=True,exist_ok=True)
        b,y,manifest=public_data.public_regions(40,quiet)
        lengths=np.array(list(map(len,b)))
    cbc=ConnectivityMeasure(kind="correlation",vectorize=True).fit_transform(b)
    out={"environment":environment(),"manifest":manifest,"signals":hash_array(np.vstack(b)),
         "filtered":hash_array(np.vstack([model.lowpass(x,C) for x in b])),"labels":hash_array(y),"profiles":{}}
    orig=umap.UMAP
    origfit=orig.fit
    spec=uu.spectral_layout
    ab=uu.find_ab_params(1.0,C["distance"])
    # Round the same fitted reference curve to a stated precision; preserve the mathematical family.
    a_fixed,b_fixed=1.576943460196,0.895060877991
    out["native_curve"]=[float(v) for v in ab]
    out["fixed_curve"]=[a_fixed,b_fixed]
    original_optimize=uu.optimize_layout_euclidean
    native_epoch=layouts._nb_optimize_layout_euclidean_single_epoch
    native_rdist=layouts.rdist
    for init in ("spectral","fixed_curve","fixed_curve_strict_math"):
        stage={}
        def factory(*a,**kw):
            return orig(*a,**kw,init="spectral",**({"a":a_fixed,"b":b_fixed} if init!="spectral" else {}))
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
                stage["optimizer_input"]={k:hash_array(np.asarray(bound.arguments[k])) for k in
                  ("head_embedding","tail_embedding","head","tail","epochs_per_sample","rng_state","a","b")}
            return original_optimize(*a,**kw)
        if init=="fixed_curve_strict_math":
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
        pde, surface, dx=fit_surface(z)
        sc, split, pr=scores(cbc,pde,y)
        stage.update(embedding=hash_array(np.vstack(e)),smooth=hash_array(np.vstack(z)),
                     surface=hash_array(surface),pde=hash_array(pde),predictions=hash_array(pr))
        out["profiles"][init]={"digests":stage,"scores":sc,"pde_stats":pde_stats(pde),"split":split}
        print("INIT_RESULT",init,json.dumps(out["profiles"][init]),flush=True)
        (args.summary_dir/"optimizer-audit.json").write_text(json.dumps(out,indent=2))
    print("INIT_AUDIT",json.dumps(out),flush=True)
if __name__=="__main__":
    main()
