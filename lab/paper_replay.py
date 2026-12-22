"""Replay the original 40-subject checkpoints. Local/private execution only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

from . import config


def ceil_filter(x, c):
    """Published Appendix 1.2 convention, preserving the lab's dtype and loop."""
    import numpy as np
    n = len(x)
    keep = max(1, int(np.ceil(n * c["cutoff"])))
    out = x.copy()
    for col in range(x.shape[1]):
        spec = np.fft.rfft(x[:, col])
        spec[keep:] = 0
        out[:, col] = np.fft.irfft(spec, n=n)
    return out


def array_digest(array):
    import numpy as np
    source = np.asarray(array)
    packed = np.ascontiguousarray(source.astype(source.dtype.newbyteorder("<"), copy=False))
    return hashlib.sha256(
        json.dumps([packed.dtype.str, source.shape]).encode() + b"\0" + packed.tobytes()
    ).hexdigest()


def compare_to_saved(folder, ref):
    import numpy as np
    if ref is None:
        return None
    with np.load(folder / "output.npz", allow_pickle=False) as data:
        aligned = all(np.array_equal(data[k], ref[k]) for k in ("y", "lengths"))
        if not aligned:
            raise ValueError("Labels or frame lengths do not align; stop paired comparisons")
        out = {"label_and_length_match": True,
               "ordered_connectivity_hash_match": array_digest(data["cbc"]) == array_digest(ref["cbc"]),
               "hashes": {k: array_digest(data[k]) for k in ("cbc", "embedding", "smoothed", "pde")}}
        for k in ("embedding", "smoothed", "pde"):
            a, b = data[k], ref[k]
            if a.shape == b.shape:
                out[k] = {"exact": array_digest(a) == array_digest(b),
                          "max_abs_difference": float(np.max(np.abs(a.astype(float)-b.astype(float))))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Verify files without fitting anything")
    args = parser.parse_args()
    ready = config.discover()
    paper_ok = "paper_40.npz" in ready["files"]
    roi_ok = "roi_40.npz" in ready["files"]
    original = ready["studyCode"]
    results = {"checkpoint_files": {"paper_40.npz": paper_ok, "roi_40.npz": roi_ok,
                                    "original_solver": original},
               "protocol": "Original checkpoint replay on one fixed five-fold split; not full Table 4",
               "status": "preflight", "phases": {}}
    target = args.summary_dir
    target.mkdir(parents=True, exist_ok=True)
    def publish():
        config.write(target / "summary.json", results)
    publish()
    print(json.dumps(results["checkpoint_files"]), flush=True)
    if args.check_only:
        return 0 if (paper_ok and roi_ok and original) else 2
    if not paper_ok:
        results["status"] = "missing_verified_paper_checkpoint"
        publish()
        return 2

    import tempfile
    import numpy as np
    from . import model
    from .run import run
    base = config.validate(dict(mode="paper_saved", selection="off"))
    previous = model.lowpass
    ref = None
    phases = [("saved_coefficients", "paper_saved", False)]
    if original:
        phases.append(("saved_embedding_refit", "paper", False))
        if roi_ok:
            phases.extend([("regional_current_floor", "roi", False),
                           ("regional_paper_ceil", "roi", True)])
    # Base repo writes participant-level intermediates. Keep them in a local
    # temporary directory and publish only this aggregate summary.
    with tempfile.TemporaryDirectory(prefix="fmri-paper-private-") as tmp:
        for name, mode, use_ceil in phases:
            print("Running", name, flush=True)
            folder = Path(tmp) / name
            folder.mkdir()
            model.lowpass = ceil_filter if use_ceil else previous
            try:
                settings = {**base, "mode": mode}
                result = run(folder, settings, lambda *args: None)
                if name != "saved_coefficients" and result["solver"] != "Local study solver":
                    raise RuntimeError("Refit did not use the verified original solver")
                if ref is None:
                    with np.load(folder / "output.npz", allow_pickle=False) as z:
                        ref = {k: z[k].copy() for k in ("y", "lengths", "cbc", "embedding", "smoothed", "pde")}
                digest = result["splitDigest"]
                if "split_digest" in results and results["split_digest"] != digest:
                    raise RuntimeError("Fold manifest changed; stop paired comparisons")
                results["split_digest"] = digest
                results["phases"][name] = {
                    "solver": result["solver"], "environment": result["environment"],
                    "scores": {k: {m: b[m] for m in ("mean", "balancedMean", "loo")}
                               for k, b in result["branches"].items()},
                    "predictions_sha256": {k: array_digest(v["predictions"])
                                           for k, v in result["branches"].items()},
                    "comparison": compare_to_saved(folder, ref),
                }
                publish()
            except Exception as error:
                results["status"] = "phase_failed"
                results["failed_phase"] = name
                results["error_type"] = type(error).__name__
                publish()
                raise
            finally:
                model.lowpass = previous
    results["status"] = "complete" if len(phases) == 4 else "partial_missing_checkpoints"
    publish()
    return 0 if len(phases) == 4 else 2


if __name__ == "__main__":
    sys.exit(main())
