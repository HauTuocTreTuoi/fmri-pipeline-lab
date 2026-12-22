"""Forensic audit of UMAP's synthetic curve-fit inputs and real-40 curve crossover.

No participant records, transformed coordinates, or individual predictions are published.
The arithmetic traces concern only the synthetic 300-point UMAP fitting curve.
"""
import argparse
import contextlib
from decimal import Decimal, localcontext
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys

import numpy as np
from scipy.optimize import curve_fit
import umap.umap_ as uu

REFERENCE = (float.fromhex("0x1.93b2910d2f103p+0"), float.fromhex("0x1.ca456b5dce133p-1"))
ALTERNATE = (float.fromhex("0x1.93b2910e13112p+0"), float.fromhex("0x1.ca456b5e73347p-1"))

def bits(x):
    return struct.pack(">d",float(x)).hex()

def dg(x):
    x=np.ascontiguousarray(x,dtype="<f8")
    return hashlib.sha256(x.tobytes()).hexdigest()

def model_terms(x,a,b,power_kind):
    exponent=2*b
    if power_kind=="vector":
        powers=x**exponent
    elif power_kind=="scalar":
        powers=np.array([math.pow(float(v),float(exponent)) for v in x])
    else:
        with localcontext() as ctx:
            ctx.prec=80
            powers=np.array([float(ctx.power(Decimal.from_float(float(v)),
                Decimal.from_float(float(exponent)))) for v in x])
    product=a*powers
    den=1.0+product
    pred=1.0/den
    return powers,product,den,pred

def compare_arrays(x,y):
    x=np.asarray(x)
    y=np.asarray(y)
    different=np.flatnonzero(x!=y)
    return {"equal":bool(np.array_equal(x,y)),"different":len(different),
        "max_abs":float(np.max(np.abs(x-y))),
        "first":None if not len(different) else {"index":int(different[0]),
          "left":bits(x[different[0]]),"right":bits(y[different[0]])}}

def trace_fit(x,y,power_kind):
    calls=[]
    def func(x,a,b):
        pw,m,d,p=model_terms(x,a,b,power_kind)
        calls.append({"parameters":[bits(a),bits(b)],"power":dg(pw),"multiply":dg(m),
              "denominator":dg(d),"prediction":dg(p),"residual":dg(p-y)})
        return p
    params,cov=curve_fit(func,x,y)
    return {"curve":[bits(v) for v in params],"values":params.tolist(),"calls":calls,
            "covariance":dg(cov)}

def arithmetic(summary_dir,label):
    # Capture actual upstream UMAP function rather than assuming its construction.
    original=uu.curve_fit
    captured={}
    def hook(func,x,y,*args,**kwargs):
        captured.update(x=x.copy(),y=y.copy(),func=func)
        return original(func,x,y,*args,**kwargs)
    uu.curve_fit=hook
    try:
        actual=uu.find_ab_params(1.0,.1)
    finally:
        uu.curve_fit=original
    x,y,f=captured["x"],captured["y"],captured["func"]
    # Synthetic curve data: equivalent formula, high precision rounding of exp.
    masked=x>=.1
    scalar_y=np.ones_like(x)
    scalar_y[masked]=[math.exp(float(-(v-.1))) for v in x[masked]]
    decimal_y=np.ones_like(x)
    with localcontext() as ctx:
        ctx.prec=80
        decimal_y[masked]=[float(ctx.exp(Decimal.from_float(float(-(v-.1))))) for v in x[masked]]
    fits={}
    for key,target,pk in [
        ("native",y,"vector"),("scalar_exp",scalar_y,"vector"),
        ("fixed_exp",decimal_y,"vector"),("scalar_power",y,"scalar"),
        ("fixed_power",y,"decimal"),("fixed_exp_and_power",decimal_y,"decimal"),
        ("scalar_exp_and_power",scalar_y,"scalar")]:
        fits[key]=trace_fit(x,target,pk)
    assert fits["native"]["curve"]==[bits(v) for v in actual], "Recreated curve calculation is not exact"
    probes={}
    for params in [(1.,1.),REFERENCE,ALTERNATE]:
        p=list(params)
        v,prod,den,pred=model_terms(x,*p,"vector")
        assert np.array_equal(pred,f(x,*p)), "Model formula does not match the installed UMAP function"
        s,sm,sd,sp=model_terms(x,*p,"scalar")
        d,dm,dd,dp=model_terms(x,*p,"decimal")
        probes[":".join(bits(z) for z in p)]={
            "vector_power":dg(v),"scalar_power":dg(s),"decimal_power":dg(d),
            "vector_vs_decimal_power":compare_arrays(v,d),"scalar_vs_decimal_power":compare_arrays(s,d),
            "vector_vs_decimal_prediction":compare_arrays(pred,dp),
            "vector_vs_scalar_prediction":compare_arrays(pred,sp)}
    from numpy.core import _multiarray_umath as mu
    cpu=os.environ.get("AUDIT_CPU","unknown")
    if Path("/proc/cpuinfo").exists():
        cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                 if s.startswith("model name")),cpu)
    out={"label":label,"cpu":cpu,"python":platform.python_version(),"platform":platform.platform(),
         "numpy":np.__version__,"scipy":__import__("scipy").__version__,
         "disable":os.environ.get("NPY_DISABLE_CPU_FEATURES"),
         "cpu_features":{k:bool(v) for k,v in mu.__cpu_features__.items()},
         "source":inspect.getsource(uu.find_ab_params),
         "x_hash":dg(x),"native_exp_target":dg(y),"scalar_exp_target":dg(scalar_y),
         "decimal_exp_target":dg(decimal_y),"native_vs_decimal_target":compare_arrays(y,decimal_y),
         "native_vs_scalar_target":compare_arrays(y,scalar_y),
         "fits":fits,"probes":probes,
         "reference_binary64":[bits(v) for v in REFERENCE],"alternate_binary64":[bits(v) for v in ALTERNATE]}
    summary_dir.mkdir(parents=True,exist_ok=True)
    (summary_dir/(label+".json")).write_text(json.dumps(out,indent=2,allow_nan=False))
    print("ARITHMETIC_JSON",json.dumps(out,allow_nan=False),flush=True)

def crossover(choice, private_dir, summary_dir):
    from . import umap_epoch_trace as trace
    original=uu.find_ab_params
    native=tuple(original(1.0,.1))
    selected=REFERENCE if choice=="reference" else ALTERNATE
    def pinned(spread,min_dist):
        if (spread,min_dist)==(1.0,.1):
            return selected
        return original(spread,min_dist)
    uu.find_ab_params=pinned
    old_argv=sys.argv
    try:
        sys.argv=["umap_epoch_trace","--profile","native","--seed","42","--private-dir",str(private_dir),
                  "--summary-dir",str(summary_dir)]
        with contextlib.redirect_stdout(io.StringIO()):
            trace.main()
    finally:
        sys.argv=old_argv
        uu.find_ab_params=original
    path=summary_dir/"optimizer-audit.json"
    out=json.loads(path.read_text())
    out["curve_choice"]=choice
    out["actual_native_curve"]=[bits(v) for v in native]
    path.write_text(json.dumps(out,indent=2,allow_nan=False))
    profile=out["profiles"]["native"]
    h=profile["digests"]
    epochs=h["training_epochs"]
    print("CROSSOVER_JSON",json.dumps({"choice":choice,"native_curve":[bits(v) for v in native],
        "forced_curve":[bits(v) for v in selected],"cpu":out["environment"]["cpu"],
        "dataset":out["manifest"]["dataset_fingerprint"],"signals":out["signals"],
        "filtered":out["filtered"],"split":profile["split"],
        "hashes":{k:v for k,v in h.items() if k!="training_epochs"},
        "epochs":[epochs[0],epochs[1],epochs[-1]],"scores":profile["scores"],
        "pde_stats":profile["pde_stats"],"pde_oof":profile["pde_oof"]}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("arithmetic","crossover"),required=True)
    p.add_argument("--label",default="auto")
    p.add_argument("--choice",choices=("reference","alternate"))
    p.add_argument("--private-dir",type=Path)
    p.add_argument("--summary-dir",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="arithmetic":
        arithmetic(a.summary_dir,a.label)
    else:
        assert a.choice and a.private_dir
        crossover(a.choice,a.private_dir,a.summary_dir)
