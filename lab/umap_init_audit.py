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
    for init in ("spectral","random"):
        stage={}
        def factory(*a,**kw):
            return orig(*a,**kw,init=init)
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
        umap.UMAP=factory
        orig.fit=capture_fit
        uu.spectral_layout=capture_spectral
        try:
            e,z=model.embed(b,C,quiet)
        finally:
            umap.UMAP=orig
            orig.fit=origfit
            uu.spectral_layout=spec
        pde, surface, dx=fit_surface(z)
        sc, split, pr=scores(cbc,pde,y)
        stage.update(embedding=hash_array(np.vstack(e)),smooth=hash_array(np.vstack(z)),
                     surface=hash_array(surface),pde=hash_array(pde),predictions=hash_array(pr))
        out["profiles"][init]={"digests":stage,"scores":sc,"pde_stats":pde_stats(pde),"split":split}
        print("INIT_RESULT",init,json.dumps(out["profiles"][init]),flush=True)
        (args.summary_dir/"init-audit.json").write_text(json.dumps(out,indent=2))
    print("INIT_AUDIT",json.dumps(out),flush=True)
if __name__=="__main__":
    main()
