"""Fixed synthetic UMAP neighborhood stage audit. No scans, labels, or scoring."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform

import numpy as np
from pynndescent.distances import euclidean as nnd_euclidean
from threadpoolctl import threadpool_info
from umap.distances import euclidean as umap_euclidean
from umap.umap_ import compute_membership_strengths, fuzzy_simplicial_set, smooth_knn_dist

N, D, K = 96, 20, 15
EXPECTED = {"points":"b2aa0f4723b5cc113f5b68e5602ba1674590b06d291e82b43ef573700d660d7c","topology":"df38f54458513dd56ac7a197b242e13c341cc49ae7e7ad4d4c914a58a4b99bd4","distances":"325a91727d3c1423e01cfb22e10785e8d178fcf228f4489f1c7e373c1ff649a9"}


def digest(a):
    a = np.asarray(a)
    x = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
    preamble = json.dumps([x.dtype.str, a.shape], separators=(",", ":")).encode()
    return hashlib.sha256(preamble + b"\0" + x.tobytes()).hexdigest()


def fixture():
    # Exact integer arithmetic and exact binary scaling, no RNG or BLAS/SVD.
    coords = []
    for i in range(N):
        row = []
        for j in range(D):
            v = (i*104729 + j*8191 + (i+3)*(j+7)*101 + (i*i+j*j)*31) % 131071 - 65535
            row.append(v // 64 if j % 3 == 0 else v)
        coords.append(row)
    x = np.array(coords, dtype=np.float32) / np.float32(128)
    edges, distances = [], []
    for i, row in enumerate(coords):
        pairs = sorted((sum((a-b)**2 for a,b in zip(row,test)), j) for j,test in enumerate(coords))[:K]
        if pairs[0] != (0, i):
            raise RuntimeError("Invalid exact nearest-neighbor fixture.")
        edges.append([j for sq, j in pairs])
        distances.append([math.sqrt(sq)/128 for sq, j in pairs])
    indices = np.asarray(edges, dtype=np.int32)
    d = np.asarray(distances, dtype=np.float32)
    got = {"points": digest(x), "topology": digest(indices), "distances": digest(d)}
    if got != EXPECTED:
        raise RuntimeError("Reference fixture bytes do not match the checked anchor.")
    return x, indices, d


def distance_table(fn, x, indices, canonical):
    observed = np.empty_like(canonical)
    for i, row in enumerate(indices):
        for j, k in enumerate(row):
            observed[i, j] = fn(x[i], x[k])
    if not np.isfinite(observed).all() or (observed < 0).any() or (np.diff(observed) < 0).any():
        raise RuntimeError("Expected finite sorted nonnegative distances on the locked topology.")
    delta = observed.astype(np.float64) - canonical
    ulp = observed.view(np.uint32).astype(np.int64) - canonical.view(np.uint32).astype(np.int64)
    return observed, {
        "digest": digest(observed),
        "different_values_vs_canonical": int(np.count_nonzero(delta)),
        "max_absolute_error_vs_canonical": float(np.max(np.abs(delta))),
        "max_float32_ulp_error_vs_canonical": int(np.max(np.abs(ulp))),
    }


def directed(indices, distances, sigmas, rhos):
    rows, cols, strengths, _ = compute_membership_strengths(indices, distances, sigmas, rhos)
    return {"row": digest(rows), "col": digest(cols), "weights": digest(strengths)}


def graph(x, indices, distances):
    sigma, rho = smooth_knn_dist(distances, float(K), local_connectivity=1.0)
    rr = directed(indices, distances, sigma, rho)
    g, gs, gr = fuzzy_simplicial_set(
        x, K, np.random.RandomState(42), "euclidean",
        knn_indices=indices, knn_dists=distances,
        set_op_mix_ratio=1.0, local_connectivity=1.0,
    )
    if not (np.array_equal(sigma, gs) and np.array_equal(rho, gr)):
        raise RuntimeError("The separated calibration did not match the funnel path.")
    g = g.tocsr()
    g.sort_indices()
    if not np.isfinite(g.data).all():
        raise RuntimeError("Nonfinite fixture graph weights.")
    return {
        "sigma": digest(sigma), "rho": digest(rho), "directed": rr,
        "symmetric": {"indices": digest(g.indices), "indptr": digest(g.indptr),
                      "weights": digest(g.data), "stored_edges": int(g.nnz)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, required=True)
    args = p.parse_args()
    x, indices, canonical = fixture()
    uf, us = distance_table(umap_euclidean, x, indices, canonical)
    pf, ps = distance_table(nnd_euclidean, x, indices, canonical)
    # Common, exact float32 local radii/scales, independent of the fitter.
    frozen_scale = np.asarray([256 + (i % 5) * 16 for i in range(N)], dtype=np.float32)
    frozen_radius = np.ascontiguousarray(canonical[:, 1])
    result = {
        "protocol":"fixed-synthetic-knn-v1",
        "inputs":EXPECTED,
        "environment": {
            "cpu":os.environ.get("AUDIT_CPU","unknown"), "platform":platform.platform(),
            "python":platform.python_version(),
            "libs":{k:importlib.metadata.version(k) for k in (
                "numpy", "scipy", "scikit-learn", "numba", "llvmlite",
                "pynndescent", "umap-learn", "threadpoolctl")},
            "threadpools":[{k:v.get(k) for k in ("internal_api","architecture","version","num_threads")} for v in threadpool_info()],
        },
        "distance":{"umap":us,"pynndescent":ps},
        "graph_canonical_distances":graph(x, indices, canonical.copy()),
        "graph_umap_distances":graph(x, indices, uf),
        "graph_pynndescent_distances":graph(x, indices, pf),
        "frozen_sigma_rho":{
            "sigma":digest(frozen_scale), "rho":digest(frozen_radius),
            "directed":directed(indices, canonical, frozen_scale, frozen_radius)
        },
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(result, indent=2) + "\n")
    print("SYNTHETIC_GRAPH_SUMMARY", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
