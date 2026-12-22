"""Frozen-mesh diagnostic: no participant rows leave the process."""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from math import factorial
import os
from pathlib import Path

import numpy as np
import scipy.ndimage as ni
import scipy.signal as signal
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.svm import SVC

from . import config, model, public_data
from .matched_real_graph_replay import C, COHORT, SETTINGS, SPLIT, mechanics, roll, smoke
from .paper_replay import ceil_filter
from .repro_diagnostic import environment, quiet
from .umap_epoch_trace import exact_digest

ARMS = ("native", "ordered_eval", "fixed_coeff", "both")


@lru_cache(maxsize=64)
def rational_stencil(width, deriv):
    # Exact-arithmetic polynomial least-squares normal equations.
    # Rows use convolution orientation, i.e. x=width,...,-width.
    points = tuple(range(width, -width-1, -1))
    moments = [sum(x**k for x in points) for k in range(11)]
    a = [[Fraction(moments[i+j]) for j in range(6)] +
         [Fraction(factorial(deriv) if i == deriv else 0)] for i in range(6)]
    for i in range(6):
        pivot = next(j for j in range(i, 6) if a[j][i])
        a[i], a[pivot] = a[pivot], a[i]
        a[i] = [x/a[i][i] for x in a[i]]
        for j in range(6):
            if j != i:
                lam = a[j][i]
                a[j] = [x-lam*y for x,y in zip(a[j],a[i])]
    return tuple(sum(a[i][-1] * x**i for i in range(6)) for x in points)


def fixed_stencil(width, deriv, delta):
    step = Fraction.from_float(float(delta)) ** deriv
    return np.asarray([float(c/step) for c in rational_stencil(width,deriv)], dtype=np.float64)


def ordered(signal2d, coeffs, width, axis):
    z = np.moveaxis(signal2d, axis, 0)
    n = z.shape[0] - 2*width
    out = np.zeros_like(z[:n])
    # Separate vector multiplies and adds, fixed order, no BLAS or fused multiply-add.
    for shift, weight in enumerate(coeffs[::-1]):
        out = np.add(out, np.multiply(z[shift:shift+n], weight))
    return np.moveaxis(out, 0, axis)


def trace_fit(mesh, dx, arm):
    native_filter = signal.savgol_filter
    native_solve, native_lstsq = np.linalg.solve, np.linalg.lstsq
    tape = {}
    retained = []
    events = []
    width = max(3, len(mesh)//10)
    keep = np.s_[width:-width, width:-width]

    def push(k, *xs):
        tape.setdefault(k, []).extend(exact_digest(x) for x in xs)

    def smooth(x, window, polyorder, deriv=0, delta=1.0, axis=-1):
        if window != 2*width+1 or polyorder != 5 or axis not in (0, 1):
            raise ValueError("unexpected frozen solver filter call")
        key = f"d{axis}_{deriv}"
        events.append(key)
        native = native_filter(x, window, polyorder, deriv=deriv, delta=delta, axis=axis)
        coeff = signal.savgol_coeffs(window, polyorder, deriv=deriv, delta=delta)
        if arm in ("fixed_coeff", "both"):
            coeff = fixed_stencil(width, deriv, delta)
        result = native
        if arm != "native":
            result = native.copy()
            if arm == "fixed_coeff":
                result[keep] = ni.convolve1d(x, coeff, axis=axis)[keep]
            else:
                center = ordered(x, coeff, width, axis)
                if axis == 0:
                    result[keep] = center[:, width:-width]
                else:
                    result[keep] = center[width:-width, :]
        push(key + ".stencil", coeff)
        push(key + ".full", result)
        push(key + ".interior", result[keep])
        retained.append(result[keep].ravel())
        return result

    first_gram = []
    first_lstsq = []

    def solve(a, b, *args, **kwargs):
        events.append("solve")
        if not first_gram:
            first_gram.extend((a.copy(), b.copy()))
        push("solve.input", a, b)
        val = native_solve(a, b, *args, **kwargs)
        push("solve.output", val)
        return val

    def lstsq(a, b, *args, **kwargs):
        events.append("lstsq")
        if not first_lstsq:
            first_lstsq.extend((a.copy(), b.copy()))
        push("lstsq.input", a, b)
        val = native_lstsq(a, b, *args, **kwargs)
        push("lstsq.output", val[0], val[2], val[3])
        return val

    signal.savgol_filter, np.linalg.solve, np.linalg.lstsq = smooth, solve, lstsq
    try:
        coeffs = model.independent_fit(mesh, dx)
    finally:
        signal.savgol_filter, np.linalg.solve, np.linalg.lstsq = native_filter, native_solve, native_lstsq
    if events[:3] != ["d0_1","d0_2","d1_1"] or Counter(events)["solve"] != 6 or Counter(events)["lstsq"] != 6:
        raise RuntimeError("solver trace did not match frozen call protocol")
    u = mesh[keep].ravel()
    ux, uxx, y = retained
    a = np.column_stack((np.ones(len(u)), u, ux, u*ux, uxx, u*uxx))
    order = np.random.default_rng(0).permutation(len(y))
    train = order[:int(.9*len(y))]
    scale = np.maximum(np.linalg.norm(a[train], ord=1, axis=0), 1e-14)
    x = a/scale
    xtrain = x[train]
    ytrain = y[train]
    # Preserve the original independent advanced-index copies; sharing one
    # array can cause BLAS to choose SYRK instead of the native expression.
    gram, rhs = x[train].T@x[train], x[train].T@y[train]
    if not all(np.array_equal(p,q) for p,q in zip(first_lstsq,(xtrain,ytrain))):
        raise RuntimeError("reconstructed regression design did not match solver")
    if not all(np.array_equal(p,q) for p,q in zip(first_gram,(gram+1e-5*np.eye(6),rhs))):
        raise RuntimeError("reconstructed Gram/RHS did not match solver")
    push("design", xtrain, ytrain)
    push("gram", gram)
    push("rhs", rhs)
    push("coefficients", coeffs)
    push("support", coeffs != 0)
    return coeffs, {k:roll(v) for k,v in tape.items()}


def prediction_summary(two_features, y):
    h = hashlib.sha256()
    outcomes = {}
    for name, cv in (("fivefold",StratifiedKFold(5,shuffle=False)),("loo",LeaveOneOut())):
        preds = np.empty(len(y), dtype=np.int64)
        margins = np.empty(len(y), dtype=np.float64)
        gamma = []
        for train,test in cv.split(two_features,y):
            if name == "fivefold":
                h.update(np.asarray([0,len(gamma),len(test),*test],dtype="<i4").tobytes())
            svc = SVC(kernel=C["kernel"], C=C["cost"], gamma="scale").fit(two_features[train],y[train])
            preds[test] = svc.predict(two_features[test])
            margins[test] = svc.decision_function(two_features[test])
            gamma.append(svc._gamma)
        m = np.abs(margins)
        outcomes[name] = {"correct": int(np.count_nonzero(preds==y)),
                          "prediction_hash":exact_digest(preds), "gamma_hash":exact_digest(gamma),
                          "margin_hash":exact_digest(margins), "min_abs_margin":float(m.min()),
                          "median_abs_margin":float(np.median(m)), "max_abs_margin":float(m.max()),
                          "near_zero_margin_count":int(np.count_nonzero(m<1e-6))}
    if h.hexdigest() != SPLIT:
        raise RuntimeError("frozen classification folds did not match")
    return outcomes


def replay(inputs, y=None):
    frozen = {k:roll([exact_digest(x) for x in vs])
              for k,vs in (("mesh",[a for a,_ in inputs]),("dx",[b for _,b in inputs]))}
    out = {}
    native = None
    for arm in ARMS:
        runs = [trace_fit(mesh,dx,arm) for mesh,dx in inputs]
        coeffs = np.asarray([x[0] for x in runs])
        stages = {k:roll([x[1][k] for x in runs]) for k in runs[0][1]}
        if arm == "native":
            native = coeffs
        row = {"stages":stages,
               "max_abs_coefficient_delta_vs_native":float(np.abs(coeffs-native).max()),
               "support_changes_vs_native":int(np.count_nonzero((coeffs!=0)!=(native!=0)))}
        if y is not None:
            row["classifier"] = prediction_summary(coeffs[:,-2:],y)
        # An independent complete solver repeat verifies all outputs on this host.
        repeats = [trace_fit(mesh,dx,arm) for mesh,dx in inputs]
        row["repeat_match"] = all(a[1]==b[1] for a,b in zip(runs,repeats))
        out[arm] = row
    return {"fixed_input":frozen,"arms":out}


def synthetic_inputs():
    result = []
    for n,dx in ((60,.125),(95,.03125),(156,.3)):
        x = np.arange(n,dtype=np.float64)[:,None]
        t = np.arange(n,dtype=np.float64)[None,:]
        mesh = (x*x + 3*t*t + 2*x*t + 7*x - 9*t)/4096
        mesh += np.remainder(3*x*x*t+7*t*t*x, 1024)/1024
        result.append((mesh,dx))
    return result


def verify_stencils():
    for width,deriv,dx in ((3,1,0.25),(9,2,.3),(15,1,1.)):
        n = 2*width+39
        z = np.arange(n,dtype=np.float64)*dx
        x = 1+z*z + z*3
        coeff = fixed_stencil(width,deriv,dx)
        out = ordered(x[:,None],coeff,width,0)[:,0]
        expect = (2*z+3)[width:-width] if deriv==1 else np.full(n-2*width,2.)
        if not np.allclose(out,expect,rtol=5e-10,atol=5e-10):
            raise RuntimeError("stencil polynomial/axis identity failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private-dir", type=Path)
    p.add_argument("--summary-dir", type=Path)
    p.add_argument("--synthetic-only",action="store_true")
    a = p.parse_args()
    if not a.summary_dir or (not a.synthetic_only and not a.private_dir):
        p.error("required output and private cache directories are missing")
    a.summary_dir.mkdir(parents=True,exist_ok=True)
    verify_stencils()
    report = {"protocol":"public-40-frozen-mesh-stencil-v1","settings":SETTINGS,
              "runner":os.environ.get("AUDIT_RUNNER","local"),"environment":environment(),
              "synthetic":replay(synthetic_inputs())}
    report["environment"]["cpu"] = os.environ.get("AUDIT_CPU",report["environment"]["cpu"])
    print("MESH_SYNTHETIC_DONE",report["runner"],flush=True)
    if not a.synthetic_only:
        smoke()
        a.private_dir.mkdir(parents=True,exist_ok=True)
        config.DATA = a.private_dir/"fixed-data"
        config.DATA.mkdir(exist_ok=True)
        model.lowpass = ceil_filter
        try:
            with (a.private_dir/"trace.log").open("w",encoding="utf-8") as f:
                with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                    b,y,manifest = public_data.public_regions(40,quiet)
                    y=np.asarray(y,dtype=np.int64)
                    if manifest["dataset_fingerprint"] != COHORT or np.bincount(y,minlength=2).tolist() != [20,20]:
                        raise RuntimeError("cohort did not match")
                    zs,stage,_ = mechanics("edge_only",b)
                    inputs = [model.grid(z) for z in zs]
                    report["real"] = replay(inputs,y=y)
                    report["real"]["fixed_input"].update({"cohort":COHORT,"folds":SPLIT,
                        "labels":exact_digest(y), "pca":exact_digest(np.vstack(b)),
                        "filtered":exact_digest(np.vstack([model.lowpass(x,C) for x in b])),
                        "embedding":stage["embedding"],"smooth":stage["smooth"]})
        except Exception as exc:
            import traceback
            frames = traceback.extract_tb(exc.__traceback__)
            print("MESH_DIAGNOSTIC",type(exc).__name__,
                  [(Path(t.filename).name,t.lineno,t.name) for t in frames[-6:]],flush=True)
            raise SystemExit(1)
    (a.summary_dir/"summary.json").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
    print("MESH_HOST_DONE",report["runner"],report["environment"]["cpu"],flush=True)


if __name__=="__main__":
    main()
