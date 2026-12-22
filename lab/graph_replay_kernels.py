"""Diagnostic float32 UMAP graph operations, not a production replacement."""
from decimal import Decimal, localcontext
import math

import numba
import numpy as np
from umap.umap_ import MIN_K_DIST_SCALE, SMOOTH_K_TOLERANCE

F32 = np.float32
ZERO = F32(0)
ONE = F32(1)
INF = F32(np.inf)
LOG2_31 = float.fromhex("0x1.3d118d66c4d4ep+2")


def _reference_exp(z):
    # Only called when the binary64 result is close enough to a binary32
    # midpoint for differences between host exp implementations to matter.
    def nearest(prec):
        with localcontext() as ctx:
            ctx.prec = prec
            exact = Decimal.from_float(float(z)).exp()
            mid = F32(float(exact))
            lo, hi = np.nextafter(mid, ZERO), np.nextafter(mid, INF)
            return min((mid, lo, hi), key=lambda f: (
                abs(Decimal.from_float(float(f)) - exact), int(f.view(np.uint32)) & 1))
    v = nearest(80)
    if v != nearest(120):
        raise ArithmeticError("float32 reference changed with Decimal precision")
    return v


@numba.njit(fastmath=False)
def rounded_exp_f32(z):
    if z == 0:
        return ONE
    # For z < -105 the exact result rounds to zero in binary32.
    if z < F32(-105.0):
        return ZERO
    v = math.exp(np.float64(z))
    r = F32(v)
    m = np.float64(r)
    if v == m:
        return r
    side = np.nextafter(r, INF if v > m else ZERO)
    boundary = (m + np.float64(side)) * .5
    # This guard is much wider than expected binary64 libm roundoff but
    # far narrower than a binary32 spacing on the ordinary domain.
    if abs(v - boundary) <= v * 2.0**-40:
        with numba.objmode(ref="float32"):
            ref = _reference_exp(z)
        return ref
    return r


@numba.njit(fastmath=False, locals={"psum": numba.types.float32,
                                   "lo": numba.types.float32,
                                   "mid": numba.types.float32,
                                   "hi": numba.types.float32})
def reference_calibration(distances, k, n_iter=64, local_connectivity=1.0, bandwidth=1.0):
    # Scoped to the public replay's frozen k and bandwidth, not a general UMAP replacement.
    if k != 31.0 or bandwidth != 1.0:
        raise ValueError("unsupported calibration settings")
    target = LOG2_31
    rho = np.zeros(distances.shape[0], dtype=np.float32)
    result = np.zeros(distances.shape[0], dtype=np.float32)
    mean_distances = np.mean(distances)
    for i in range(distances.shape[0]):
        lo, hi, mid = ZERO, INF, ONE
        ith_distances = distances[i]
        non_zero_dists = ith_distances[ith_distances > 0.0]
        if non_zero_dists.shape[0] >= local_connectivity:
            index = int(np.floor(local_connectivity))
            interpolation = local_connectivity - index
            if index > 0:
                rho[i] = non_zero_dists[index - 1]
                if interpolation > SMOOTH_K_TOLERANCE:
                    rho[i] += interpolation * (non_zero_dists[index] - non_zero_dists[index - 1])
            else:
                rho[i] = interpolation * non_zero_dists[0]
        elif non_zero_dists.shape[0] > 0:
            rho[i] = np.max(non_zero_dists)
        for _ in range(n_iter):
            psum = ZERO
            for j in range(1, distances.shape[1]):
                d = distances[i, j] - rho[i]
                if d > 0:
                    psum += rounded_exp_f32(-(d / mid))
                else:
                    psum += ONE
            if abs(psum - target) < SMOOTH_K_TOLERANCE:
                break
            if psum > target:
                hi = mid
                mid = (lo + hi) / 2.0
            else:
                lo = mid
                if hi == INF:
                    mid *= 2
                else:
                    mid = (lo + hi) / 2.0
        result[i] = mid
        mean = np.mean(ith_distances) if rho[i] > 0.0 else mean_distances
        if result[i] < MIN_K_DIST_SCALE * mean:
            result[i] = MIN_K_DIST_SCALE * mean
    return result, rho


@numba.njit(fastmath=False)
def reference_membership(ids, distances, sigmas, rhos, return_dists=False, bipartite=False):
    rows = np.zeros(ids.size, dtype=np.int32)
    cols = np.zeros(ids.size, dtype=np.int32)
    vals = np.zeros(ids.size, dtype=np.float32)
    out_dists = np.zeros(ids.size, dtype=np.float32) if return_dists else None
    for i in range(ids.shape[0]):
        for j in range(ids.shape[1]):
            nbr = ids[i, j]
            if nbr == -1:
                continue
            delta = distances[i, j] - rhos[i]
            if not bipartite and nbr == i:
                val = ZERO
            elif delta <= ZERO or sigmas[i] == ZERO:
                val = ONE
            else:
                val = rounded_exp_f32(-(delta / sigmas[i]))
            ix = i * ids.shape[1] + j
            rows[ix], cols[ix], vals[ix] = i, nbr, val
            if return_dists:
                out_dists[ix] = distances[i, j]
    return rows, cols, vals, out_dists
