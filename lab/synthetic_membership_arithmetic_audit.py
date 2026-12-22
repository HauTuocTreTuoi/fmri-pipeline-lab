"""Deterministic arithmetic experiment on the locked synthetic UMAP graph only."""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import struct

import numba
import numpy as np
from scipy import sparse
from umap.umap_ import compute_membership_strengths

from lab.synthetic_graph_stage_audit import EXPECTED, N, digest, fixture


@lru_cache(maxsize=16384)
def float32_fraction(bits):
    """Decode a finite positive IEEE binary32 as its exact rational value."""
    return Fraction(struct.unpack("<f", struct.pack("<I", bits))[0])


def round32(value):
    """Round an exact rational to nearest-even binary32, returning its bits."""
    if value < 0:
        return round32(-value) | 0x80000000
    hi = 0x7F7FFFFF
    if value > float32_fraction(hi):
        raise ValueError("This fixture does not support overflowing arithmetic.")
    lo = 0
    while lo < hi:
        m = (lo + hi + 1) // 2
        if float32_fraction(m) <= value:
            lo = m
        else:
            hi = m - 1
    if value == float32_fraction(lo):
        return lo
    d_low = value - float32_fraction(lo)
    d_high = float32_fraction(lo + 1) - value
    return lo + int(d_high < d_low or (d_high == d_low and (lo & 1)))


def from32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def rational_f32(value):
    return Fraction(float(value))


def rounded_exp32(argument_bits):
    """Round exp of the fixed float32 input, requiring a one-bin error interval."""
    z = Decimal.from_float(from32(argument_bits))
    if z == 0:
        return 0x3F800000
    if z <= -128:
        return 0  # exp(-128) is smaller than 2^-150, the first rounding midpoint.
    if z > 0:
        raise ValueError("Only nonpositive membership exponents are expected.")
    for prec in (60, 120, 240):
        with localcontext() as ctx:
            ctx.prec = prec
            w = z.exp()
            # Decimal.exp is correctly rounded. The adjacent Decimal values
            # bracket the true result even on a power-of-ten spacing boundary.
            low = round32(Fraction(w.next_minus(context=ctx)))
            high = round32(Fraction(w.next_plus(context=ctx)))
            if low == high:
                return low
    raise ArithmeticError("Could not resolve the binary32 exp rounding bin.")


def traced_membership(indices, distances, sigma, rho):
    d = np.zeros(indices.shape, dtype=np.float32)
    arg = np.zeros(indices.shape, dtype=np.float32)
    weights = np.zeros(indices.shape, dtype=np.float32)
    active = np.zeros(indices.shape, dtype=np.bool_)
    for i in range(indices.shape[0]):
        for j in range(indices.shape[1]):
            k = indices[i, j]
            if k == -1 or k == i:
                continue
            delta = np.float32(distances[i, j] - rho[i])
            d[i, j] = delta
            if delta <= 0.0 or sigma[i] == 0.0:
                weights[i, j] = 1.0
            else:
                z = np.float32(-np.float32(delta / sigma[i]))
                active[i, j] = True
                arg[i, j] = z
                weights[i, j] = np.exp(z)
    return d, arg, weights, active


def reference(indices, distances, sigma, rho):
    d = np.zeros(indices.shape, dtype=np.float32)
    arg = np.zeros(indices.shape, dtype=np.float32)
    weights = np.zeros(indices.shape, dtype=np.float32)
    active = np.zeros(indices.shape, dtype=np.bool_)
    for i in range(indices.shape[0]):
        for j in range(indices.shape[1]):
            k = indices[i, j]
            if k == -1 or k == i:
                continue
            delta = round32(rational_f32(distances[i, j]) - rational_f32(rho[i]))
            v = from32(delta)
            d[i, j] = v
            if v <= 0.0 or sigma[i] == 0.0:
                weights[i, j] = 1.0
            else:
                z = round32(-rational_f32(v) / rational_f32(sigma[i]))
                active[i, j] = True
                arg[i, j] = from32(z)
                weights[i, j] = from32(rounded_exp32(z))
    return d, arg, weights, active


def apply_reference_exp(arg, active, weights):
    w = weights.copy()
    for ij in zip(*np.nonzero(active)):
        w[ij] = from32(rounded_exp32(int(arg[ij].view(np.uint32))))
    return w


def compare(a, b, mask=None):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if mask is not None:
        a, b = a[mask], b[mask]
    ai, bi = a.view(np.uint32), b.view(np.uint32)
    aa, bb = a.astype(np.float64), b.astype(np.float64)
    # Monotone bit order across negatives and positives, including signed zero.
    ai = np.where(ai >> 31, ~ai, ai ^ np.uint32(0x80000000)).astype(np.int64)
    bi = np.where(bi >> 31, ~bi, bi ^ np.uint32(0x80000000)).astype(np.int64)
    return {"different_bits": int(np.count_nonzero(ai != bi)),
            "max_abs": float(np.max(np.abs(aa - bb), initial=0)),
            "max_ulp": int(np.max(np.abs(ai - bi), initial=0))}


def symmetric_reference(indices, w):
    n = len(indices)
    edges = {}
    for i, (ind_row, weights) in enumerate(zip(indices, w)):
        for j, v in zip(ind_row, weights):
            j = int(j)
            if j != -1 and v != 0:
                if (i, j) in edges:
                    raise ValueError("This fixture requires distinct directed pairs.")
                edges[i, j] = rational_f32(v)
    keys = sorted(edges.keys() | {(j, i) for i, j in edges})
    indptr = [0]
    cols, data = [], []
    gi = 0
    for i, j in keys:
        while gi < i:
            indptr.append(len(cols))
            gi += 1
        a, b = edges.get((i, j), 0), edges.get((j, i), 0)
        add = float32_fraction(round32(a + b))
        product = float32_fraction(round32(a * b))
        weight = from32(round32(add - product))
        if weight != 0:
            cols.append(j)
            data.append(weight)
    while len(indptr) <= n:
        indptr.append(len(cols))
    return (np.asarray(indptr, dtype=np.int32), np.asarray(cols, dtype=np.int32),
            np.asarray(data, dtype=np.float32))


def scipy_union(rows, cols, weights, n):
    graph = sparse.coo_matrix((weights.ravel(), (rows, cols)), shape=(n, n))
    graph.eliminate_zeros()
    transpose = graph.transpose()
    union = graph + transpose - graph.multiply(transpose)
    union.eliminate_zeros()
    union = union.tocsr()
    union.sort_indices()
    return union.indptr, union.indices, union.data


def graph_hashes(graph):
    indptr, indices, weights = graph
    return {"indptr": digest(indptr), "indices": digest(indices),
            "weights": digest(weights), "stored_edges": len(weights)}


def experiment(indices, distances, sigma, rho, strict, trace_strict, trace_fast):
    rows, cols, native_w, _ = compute_membership_strengths(indices, distances, sigma, rho)
    rows_s, cols_s, strict_w, _ = strict(indices, distances, sigma, rho)
    if not (np.array_equal(rows_s, rows) and np.array_equal(cols_s, cols)):
        raise RuntimeError("Membership row/column output changed under strict compilation.")
    native_w = native_w.reshape(indices.shape)
    strict_w = strict_w.reshape(indices.shape)
    ref_d, ref_z, ref_w, ref_active = reference(indices, distances, sigma, rho)
    local_graph = scipy_union(rows, cols, ref_w, len(indices))
    fixed_graph = symmetric_reference(indices, ref_w)
    stages = {}
    for name, kernel, uninstrumented in (
        ("strict", trace_strict, strict_w), ("fast", trace_fast, native_w)):
        d, z, w, active = kernel(indices, distances, sigma, rho)
        stages[name] = {
            "delta": digest(d), "exponent_argument": digest(z), "weights_after_cast": digest(w),
            "active": digest(active),
            "unmodified_vs_observed": compare(uninstrumented, w),
            "active_matches_reference": bool(np.array_equal(active, ref_active)),
            "delta_vs_ref": compare(d, ref_d),
            "argument_vs_ref": compare(z, ref_z, ref_active),
            "native_exp_vs_decimal_on_same_argument": compare(w, apply_reference_exp(z, active, w), active),
        }
    return {
        "input": {k: digest(v) for k, v in (
            ("indices", indices), ("distances", distances), ("sigma", sigma), ("rho", rho))},
        "unmodified_native": digest(native_w), "strict_uninstrumented": digest(strict_w),
        "active_exp_edges": int(np.count_nonzero(ref_active)),
        "reference": {"delta": digest(ref_d), "exponent_argument": digest(ref_z),
                      "weights_after_cast": digest(ref_w), "active": digest(ref_active)},
        "native_vs_reference": compare(native_w, ref_w),
        "strict_vs_reference": compare(strict_w, ref_w),
        "native_vs_strict": compare(native_w, strict_w),
        "native_symmetric": graph_hashes(scipy_union(rows, cols, native_w, len(indices))),
        "reference_symmetric": graph_hashes(fixed_graph),
        "scipy_symmetric_on_reference_weights": graph_hashes(local_graph),
        "staged": stages,
    }


def edge_case_fixture():
    # Neighborless and self edges, zero sigma, <=0 distance adjustment,
    # the exp-to-zero boundary, and one positive subnormal weight.
    idx = np.array([[0, 1, 2, -1], [1, 0, 2, 3], [2, 0, 1, 3], [3, 0, 1, 2]], dtype=np.int32)
    d = np.array([[0, 100, 104, 0], [0, 2, 4, 8], [0, 1, 2, 4], [0, 1, 32, 64]], dtype=np.float32)
    sigma = np.array([1, 0, 1, 2], dtype=np.float32)
    rho = np.array([0, 1, 2, 0], dtype=np.float32)
    return idx, d, sigma, rho


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    if importlib.metadata.version("umap-learn") != "0.5.7":
        raise RuntimeError("This experiment is specific to UMAP 0.5.7.")
    _, indices, distances = fixture()
    sigma = np.asarray([256 + (i % 5) * 16 for i in range(N)], dtype=np.float32)
    rho = np.ascontiguousarray(distances[:, 1])
    local_types = {"knn_dists": numba.types.float32[:, ::1], "sigmas": numba.types.float32[::1],
                   "rhos": numba.types.float32[::1], "val": numba.types.float32}
    strict = numba.njit(compute_membership_strengths.py_func, locals=local_types,
                        parallel=True, fastmath=False)
    trace_strict = numba.njit(traced_membership, fastmath=False)
    trace_fast = numba.njit(traced_membership, fastmath=True)
    normal = experiment(indices, distances, sigma, rho, strict, trace_strict, trace_fast)
    boundary = experiment(*edge_case_fixture(), strict, trace_strict, trace_fast)
    result = {
        "protocol": "fixed-synthetic-membership-arithmetic-v1",
        "base_fixture_anchors": EXPECTED,
        "environment": {"cpu": os.environ.get("AUDIT_CPU", "unknown"), "platform": platform.platform(),
                        "python": platform.python_version(),
                        "libs": {k: importlib.metadata.version(k) for k in (
                            "numpy", "scipy", "scikit-learn", "numba", "llvmlite", "umap-learn")}},
        "fixed_membership": normal, "edge_cases": boundary,
    }
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("MEMBERSHIP_TRACE_SUMMARY", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
