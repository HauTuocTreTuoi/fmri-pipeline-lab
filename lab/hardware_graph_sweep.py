"""Synthetic UMAP graph portability only: 2,500 fixtures per runner, no fMRI."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from decimal import Decimal, localcontext
from pathlib import Path

import numba
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_info
from umap.distances import euclidean
from umap.umap_ import compute_membership_strengths, smooth_knn_dist

FAMILIES=("rho_boundary","ordinary","underflow","near_tied_neighbors","asymmetric")
N=4
PER_FAMILY=500
PROTOCOL="fixed-umap-hardware-sweep-v1"
EXPECTED_ANCHOR="ac2582bdb8f9ac82d2b2712a8f0388f0bf667cbad530f2b426cc19d4ea8ac7d4"
F32=np.float32
ZERO=F32(0)
ONE=F32(1)
STRICT=numba.njit(fastmath=False,parallel=True)(compute_membership_strengths.py_func)


def digest(x):
    x=np.asarray(x)
    a=np.ascontiguousarray(x.astype(x.dtype.newbyteorder("<"),copy=False))
    header=json.dumps([a.dtype.str,x.shape],separators=(",",":")).encode("ascii")
    return hashlib.sha256(header+b"\0"+a.tobytes()).hexdigest()


def anchor(hashes):
    return hashlib.sha256(json.dumps(hashes,separators=(",",":")).encode("ascii")).hexdigest()


def fp(x):
    return Decimal.from_float(float(x))


def rn32_positive(x):
    """Pick nearest binary32 value with exact decimal distances and ties-to-even."""
    if x < 0:
        raise ValueError("reference expected a nonnegative intermediate")
    mid=F32(float(x))
    lo=np.nextafter(mid,ZERO,dtype=np.float32)
    hi=np.nextafter(mid,F32(np.inf),dtype=np.float32)
    choices=(mid,lo,hi)
    return min(choices,key=lambda y:(abs(fp(y)-x),int(y.view(np.uint32))&1))


def oracle(i,j,d,r,s,prec=72):
    if i==j:
        return ZERO
    if s==0 or d<=r:
        return ONE
    with localcontext() as ctx:
        ctx.prec=prec
        diff=rn32_positive(fp(d)-fp(r))
        q=rn32_positive(fp(diff)/fp(s))
        return rn32_positive((-fp(q)).exp())


def fixture(f,t):
    # Exact constructed integers and dyadics. No process RNG, transcendental
    # functions, BLAS or fitted data in inputs. t is also carried by coordinates.
    family_index=FAMILIES.index(f)
    base=t+1000*(family_index+1)
    coords=np.array([
        [base*64+2, -base*16+3, 7+base%23, 11, 17, 23, 29, 31],
        [base*64+2+4096, -base*16+3, 7+base%23, 11+(t%5), 17, 23, 29, 31],
        [base*64+2, -base*16+3+4096, 7+base%23, 11+((t//5)%5), 17, 23, 29, 31],
        [base*64+2-4096, -base*16+3, 7+base%23, 11, 17+((t//25)%5), 23, 29, 31],
    ],dtype=np.int32)
    if f!="near_tied_neighbors":
        for i in range(1,N):
            for j in range(1,coords.shape[1]):
                coords[i,j]+=((i*1879+j*2017+t*(i+j+7)+family_index*523)%16381)-8190
    x=coords.astype(np.float32)*F32(1/64)
    ids=np.array([[i]+[j for j in range(N) if j!=i] for i in range(N)],dtype=np.int32)
    d=np.zeros((N,N),dtype=np.float32)
    s=np.empty(N,dtype=np.float32)
    r=np.empty(N,dtype=np.float32)
    for i in range(N):
        base_r=F32(1+(t+3*i)/512)
        if f=="rho_boundary":
            # Position d across one representable step above/below rho.
            r[i]=base_r
            s[i]=F32(2**(-(t%17)-2))
            d[i,1:]=[np.nextafter(base_r,ZERO,dtype=np.float32),base_r,
                     np.nextafter(base_r,F32(np.inf),dtype=np.float32)]
        elif f=="ordinary":
            r[i]=F32((t%23+1+i)/32)
            s[i]=F32((t%63+1+i)/64)
            d[i,1:]=[r[i]+s[i]*F32(k+(t%127)/128) for k in (0.25,1.5,6.0)]
        elif f=="underflow":
            r[i]=F32((t%11+i)/32)
            s[i]=F32(2**(-(t%11)))
            z=F32(84+(t%112+i)/4)
            d[i,1:]=[r[i]+s[i]*(z+F32(k)) for k in (0,4,8)]
        elif f=="near_tied_neighbors":
            r[i]=base_r
            s[i]=F32((t%13+1+i)/32)
            z=F32(base_r+F32(.25))
            d[i,1:]=[z,np.nextafter(z,F32(np.inf),dtype=np.float32),z+F32(.125)]
        else:
            r[i]=F32((t%17+i)/16)
            s[i]=ZERO if (t+5*i)%41==0 else F32((t%123+1+i)/128)
            d[i,1:]=[F32(k+(t%157+i)/256) for k in (.5,1.25,8.0)]
    sig=digest(np.concatenate((coords.astype(np.float32).ravel(),d.ravel(),s,r)))
    return coords,x,ids,d,s,r,sig


def stage_distance(coords,x):
    observed=np.zeros((N,N),dtype=np.float32)
    exact=[]
    for i in range(N):
        q=[]
        for j in range(N):
            delta=coords[i].astype(np.int64)-coords[j].astype(np.int64)
            q.append(int(delta@delta))
            observed[i,j]=euclidean(x[i],x[j])
        exact.append(sorted(range(N),key=lambda j:(q[j],j)))
    exact=np.array(exact,dtype=np.int32)
    # Frozen tie break is numeric point ID, including for the measured order.
    order=np.argsort(observed,axis=1,kind="stable").astype(np.int32)
    return digest(observed),digest(order),int(np.count_nonzero(order!=exact))


def union(rows,cols,w):
    directed=csr_matrix((w,(rows,cols)),shape=(N,N),dtype=np.float32)
    sym=directed+directed.T-directed.multiply(directed.T)
    sym.sum_duplicates()
    sym.eliminate_zeros()
    sym.sort_indices()
    if (sym!=sym.T).nnz:
        raise RuntimeError("fixture graph lost symmetry")
    return anchor([digest(sym.indices),digest(sym.indptr),digest(sym.data)])


def block(fn,ids,d,s,r):
    rows,cols,w,_=fn(ids,d,s,r)
    if not (np.array_equal(rows,np.repeat(np.arange(N),N)) and np.array_equal(cols,ids.ravel())):
        raise RuntimeError("directed edge structure changed with frozen topology")
    if not np.isfinite(w).all() or (w<0).any() or (w>1).any() or (w[rows==cols]!=0).any():
        raise RuntimeError("invalid edge weight")
    if (np.diff(w.reshape(N,N)[:,1:],axis=1)>0).any():
        raise RuntimeError("within-row monotonicity was violated")
    return rows,cols,w


def metric(n,r):
    # All weights are finite & nonnegative, so binary32 bit order is numeric.
    err=np.abs(n.astype(np.float64)-r.astype(np.float64))
    ulp=np.abs(n.view(np.uint32).astype(np.int64)-r.view(np.uint32).astype(np.int64))
    return [int(np.count_nonzero(err)),int(np.max(ulp)),float(np.max(err)),
            int(np.count_nonzero((n==ZERO)!=(r==ZERO)))]


def run_case(f,t):
    coords,x,ids,d,s,r,inp=fixture(f,t)
    dist,order,order_swaps=stage_distance(coords,x)
    # Run calibration per fixture: concatenating fixtures would change the
    # global mean-distance term of UMAP's minimum sigma.
    cs,cr=smooth_knn_dist(d,float(N),local_connectivity=1.0)
    if not (np.isfinite(cs).all() and np.isfinite(cr).all() and (cs>=0).all() and (cr>=0).all()):
        raise RuntimeError("invalid local calibration output")
    _,_,cw=block(compute_membership_strengths,ids,d,cs,cr)
    rows,cols,native=block(compute_membership_strengths,ids,d,s,r)
    _,_,strict=block(STRICT,ids,d,s,r)
    ref=np.array([oracle(i,j,d[i,z],r[i],s[i]) for i in range(N)
                  for z,j in enumerate(ids[i])],dtype=np.float32)
    if t%50==0:
        hi=np.array([oracle(i,j,d[i,z],r[i],s[i],112) for i in range(N)
                     for z,j in enumerate(ids[i])],dtype=np.float32)
        if not np.array_equal(ref,hi):
            raise RuntimeError("reference changed at higher Decimal precision")
        rerun=block(compute_membership_strengths,ids,d,s,r)[2]
        if not np.array_equal(native,rerun):
            raise RuntimeError("repeat was not byte-identical inside one runner")
    return {
        "id":f+":"+str(t), "family":f, "input":inp,
        "stages":{"distance":dist,"neighbor_order":order,"calibration_sigma":digest(cs),
                  "calibration_rho":digest(cr),"calibrated_weights":digest(cw),
                  "native_frozen_weights":digest(native),"strict_frozen_weights":digest(strict),
                  "reference_weights":digest(ref),
                  "native_union":union(rows,cols,native),"strict_union":union(rows,cols,strict),
                  "reference_union":union(rows,cols,ref)},
        "distance_order_changes_vs_exact":order_swaps,
        "native_error":metric(native,ref),"strict_error":metric(strict,ref),
        "native_vs_strict":metric(native,strict),
    }


def environment():
    libs=("numpy","scipy","scikit-learn","umap-learn","numba","llvmlite","pynndescent","threadpoolctl")
    pools=[{k:v.get(k) for k in ("internal_api","architecture","version","num_threads")} for v in threadpool_info()]
    return {"label":os.environ.get("AUDIT_RUNNER","local"), "cpu":os.environ.get("AUDIT_CPU",platform.processor()),
            "platform":platform.platform(),"machine":platform.machine(),"python":platform.python_version(),
            "numba_threads":numba.get_num_threads(),"numba_target":os.environ.get("NUMBA_CPU_NAME"),
            "libraries":{x:importlib.metadata.version(x) for x in libs},"threadpools":pools}


def execute(smoke=False):
    if numba.get_num_threads()!=1:
        raise RuntimeError("run with exactly one active Numba thread")
    range_values=(0,1,37,249,499) if smoke else range(PER_FAMILY)
    cases=[run_case(f,t) for f in FAMILIES for t in range_values]
    if len({x["id"] for x in cases})!=len(cases) or len({x["input"] for x in cases})!=len(cases):
        raise RuntimeError("fixture identity or canonical inputs were repeated")
    got=anchor([x["input"] for x in cases])
    if not smoke and got!=EXPECTED_ANCHOR:
        raise RuntimeError("full fixture anchor failed the predeclared guard")
    return {"protocol":PROTOCOL,"input_anchor":got,
            "environment":environment(),"case_count":len(cases),"cases":cases}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not a.smoke and a.summary is None:
        p.error("--summary is required for the full sweep")
    if a.smoke and a.summary is not None:
        p.error("--smoke emits its aggregate to stdout only")
    out=execute(a.smoke)
    s={k:v for k,v in out.items() if k!="cases"}
    s["native_nonexact"]=sum(z["native_error"][0]>0 for z in out["cases"])
    s["strict_nonexact"]=sum(z["strict_error"][0]>0 for z in out["cases"])
    if a.summary:
        a.summary.parent.mkdir(parents=True,exist_ok=True)
        a.summary.write_text(json.dumps(out,separators=(",",":"))+"\n",encoding="utf-8")
    print("HARDWARE_SWEEP_SMOKE" if a.smoke else "HARDWARE_SWEEP_PLATFORM",json.dumps(s),flush=True)


if __name__=="__main__":
    main()
