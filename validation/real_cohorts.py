"""Run the application's real-data backend and emit aggregate diagnostics only.

Run from the repository root with python -m validation.real_cohorts.
Exact replication needs the original fMRI_Pipeline_Lab.zip in the supported
local location. Use --public-40 for the fresh Nilearn scan download instead.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

# Historic windows and colab fixed regional input results. Scores in percent.
REFERENCE = {
    40: {"windows": [57.50, 87.50, 50, 37.50],
         "colab": [57.50, 87.50, 42.50, 7.50]},
    226: {"windows": [57.11845, 72.201884, 51.93874396, 54.42478],
          "colab": [57.11845, 72.201884, 52.12342995, 47.3451]},
}
KEYS = ["all", "selected", "pde", "pde_loo"]
PAPER = [None, 90, 75, 72.5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-40", action="store_true")
    parser.add_argument("--cohort", choices=["40", "226", "both"], default="both")
    parser.add_argument("--modes", nargs="+", choices=["saved", "roi", "paper_saved", "paper"],
                        default=["saved", "roi", "paper_saved", "paper"])
    parser.add_argument("--strict", action="store_true",
                        help="Exit nonzero if a saved historical baseline differs by over 0.0051 pp.")
    opts = parser.parse_args()
    from lab.config import DATA, RUNS, discover, HASHES
    from lab.run import run
    import numpy as np
    from scipy.stats import spearmanr
    ready = discover()
    folder = RUNS / time.strftime("validation-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    modes = [(40, "scans")] if opts.public_40 else [
        (n, mode) for n in (40, 226) if opts.cohort in (str(n), "both")
        for mode in opts.modes if n == 40 or not mode.startswith("paper")]
    print("VALIDATION_ENV", platform.system(), platform.machine(), platform.python_version(), flush=True)
    print("CHECKPOINTS", json.dumps(ready), flush=True)
    outcomes = []
    for n, mode in modes:
        required = {"roi": f"roi_{n}.npz", "saved": f"features_{n}.npz",
                    "paper": "paper_40.npz", "paper_saved": "paper_40.npz"}.get(mode)
        row = {"cohort": n, "mode": mode}
        outcomes.append(row)
        if required and required not in ready["files"]:
            row.update(status="blocked", missing=required)
            print("AGGREGATE", json.dumps(row), flush=True)
            continue
        if mode in ("roi", "paper") and not ready["studyCode"]:
            row.update(status="blocked", reason="The original study solver was not found.")
            print("AGGREGATE", json.dumps(row), flush=True)
            continue
        dest = folder / f"{n}-{mode}"
        dest.mkdir()
        stage = [0]
        last = [-1]

        def update(p, m):
            stage[0] = p
            if p // 10 != last[0]:
                # Do not print source URLs, filenames or subject-specific information.
                last[0] = p // 10
                print(f"PROGRESS {n} {mode} {p}%", file=public_out, flush=True)

        cfg = {"cohort": n, "mode": mode, "selection": "benchmark", "folds": 5,
               "shuffle": n == 226, "repeats": 200 if n == 226 else 1,
               "splitSeed": 0, "neighbors": 31, "distance": .1, "seed": 42,
               "cutoff": .1136, "cost": 2.5, "terms": "pair", "kernel": "rbf"}
        public_out = sys.stdout
        try:
            with (dest / "private.log").open("w", encoding="utf-8") as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    r = run(dest, cfg, update)
            b = r["branches"]
            actual = [b["all"]["mean"], b["selected"]["mean"], b["pde"]["mean"], b["pde"]["loo"]]
            reference = {"paper": PAPER} if mode.startswith("paper") else REFERENCE[n]
            deltas = {name: {key: round(a - e, 6) for key, a, e in zip(KEYS, actual, expected)
                             if e is not None} for name, expected in reference.items()}
            row.update(status="completed", solver=r["solver"], frames=sum(r["lengths"]),
                       cases=sum(r["labels"]), scores=dict(zip(KEYS, actual)), deltas_pp=deltas,
                       selected_features=len(r["chosen"]), elapsed_seconds=r["elapsed"],
                       environment=r["environment"])
            with np.load(dest / "output.npz", allow_pickle=False) as a:
                row["spatial_nonzero"] = int(np.any(a["pde"][:, 2:] != 0, axis=1).sum())
                expected_name = "paper_40.npz" if mode.startswith("paper") else f"features_{n}.npz"
                if expected_name in ready["files"] and mode != "scans":
                    with np.load(DATA / "data" / expected_name, allow_pickle=False) as ref:
                        expected_pde = ref["pde"]
                        if n == 40:
                            expected_pde = expected_pde[:, [0, 1, 3, 5, 2, 4]]
                        row["cbc_max_abs_diff"] = float(np.max(np.abs(a["cbc"] - ref["cbc"])))
                        row["pde_rows_changed"] = int(np.any(~np.isclose(
                            a["pde"], expected_pde, atol=1e-6, rtol=1e-5), axis=1).sum())
                        if a["embedding"].shape == ref["embedding"].shape:
                            rng = np.random.default_rng(2026)
                            i, j = rng.integers(0, len(a["embedding"]), size=(2, 50000))
                            d = lambda z: np.linalg.norm(z[i] - z[j], axis=1)
                            rho = spearmanr(d(a["embedding"]), d(ref["embedding"])).statistic
                            row["embedding_distance_spearman"] = float(rho) if np.isfinite(rho) else None
            if mode in ("saved", "paper_saved"):
                key = "paper" if mode == "paper_saved" else "windows"
                row["saved_baseline_matches"] = all(abs(v) <= .0051 for v in deltas[key].values())
        except Exception as exc:
            # The private log can contain the upstream file names and IDs.
            # In a public CI job emit only the exception class and coarse stage.
            row.update(status="failed", error_type=type(exc).__name__, stage_percent=stage[0])
            if mode == "scans" and stage[0] == 2:
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None)
                if status is not None:
                    row["http_status"] = int(status)
                msg = str(exc).lower()
                row["download_diagnostic"] = next((label for token, label in (
                    ("not a gzip", "invalid gzip response"),
                    ("unknown archive", "invalid archive response"),
                    ("uncompress", "archive extraction failed"),
                    ("permission", "write permission failed"),
                    ("ssl", "TLS failed"),
                    ("http", "HTTP failed"),
                    ("timed out", "timeout"),
                    ("file", "expected download file missing")) if token in msg), "unknown download error")
            with (dest / "private.log").open("a", encoding="utf-8") as log:
                import traceback
                traceback.print_exc(file=log)
        print("AGGREGATE", json.dumps(row, allow_nan=False), flush=True)
        (folder / "aggregate.json").write_text(json.dumps(outcomes, indent=2, allow_nan=False),
                                                encoding="utf-8")
    bad = any(r["status"] != "completed" for r in outcomes)
    mismatch = any(r.get("saved_baseline_matches") is False for r in outcomes)
    if bad or (opts.strict and mismatch):
        sys.exit(1)


if __name__ == "__main__":
    main()
