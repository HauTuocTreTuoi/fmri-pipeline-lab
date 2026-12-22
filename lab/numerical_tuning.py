"""Numerical environment calibration with frozen model settings.

All runs start from parcels independently extracted under strict arithmetic.
Each profile is executed in a fresh process with a separate JIT cache.
Only aggregate fingerprints, scores and timings are written to artifacts.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from lab import deterministic_audit as audit

# Reference fingerprints from successful workflow 50990195992 (strict on 3 CPUs).
REFERENCE_HASHES = {
    "40": {
        "cohort": "3d33d692a11d425716cc3dfd7e921d687bc004f2357fc6eae8faccb96c2df69d",
        "parcels": "99274dfe17846a9a6fd1606d4845e44957d44ae028ccc22f7e8650a82de74e1b",
        "labels": "5a4fca655e31661fd68fc3c838f76e1cb25e8135c214c29a277556cc0b11cf67",
        "pca": "fa452aecfd32be7293d819ee48ef12cd5f7d91c82a36e1ffb17e8995b696d905",
        "connectivity": "e750227d333ce3365390904ff548200c22cb271730374aea6a3e08729820a01f",
        "filtered": "a81d4346ea2f8c563717d3d26dcace90e171c7030490a2611ee1b1666e96d311",
        "curve": "b7969ef518ead129570b37b2900111cae72ae789f5d56dbfc1af47e71f89d14b",
        "graph_indices": "9acc840093b3f3a4bdca21219832164b5fa92b23950b1c0696e5ee0f34b4c96a",
        "graph_indptr": "18e95a0d79d7f76e3e4f466e4fa6a31a65d86124c69082d896b50ebe8ab57d5a",
        "graph_weights": "8f9bf11f607fbd1e01f8a81663974f0a1c933358d63dabc09ec84aff5bb062fd",
        "training_embedding": "1ab12b9b542953a97633ba8dc34fedef93bd9ee1091f99a1392e4d296cd232c0",
        "embedding": "6f9ad344542fbf41e239cb2b6fd8affb42955e9af347a05d1bfc090edcc2e625",
        "smoothed": "29d0883016229f3a6a6fc79dbf688582f1a11fe15674bf8645d5eae2c15dd615",
        "xgb_surfaces": "424e9c519e1f4de4d5f70266d6455fb53daeb0a1750d3c9b3a267c8e18510aeb",
        "pde_coefficients": "64f05ce51ef04537e023433889c63382ea8a31fd5892941b23bc839185a07a23",
        "pde_rounded_10dp": "bd3fcd5eb8530210889309e5fd8cceb33025ba16d5aaccda0440d6666b7d8716",
        "splits": "5a6c21b03bf5cd24cc0e8216ad2f28ba5a0330e5fe046e4f560578a2acbbfd1d",
        "all_cv_predictions": "caba0291947876acc6adcde47ec11a6ff51dd4e066dd5bff9718f88dfafba921",
        "pde_cv_predictions": "a14a72e95b1b91c8844882b41c766af747c90f2fd04bc9d1deecabc9c1cbcafe",
        "selected_cv_predictions": "2612932cdf59a4471b34d701b766048b99e95a466098f3f3152f55e2ab7565d1",
        "all_loo_predictions": "9f5746382d2a08a29ee634e47417b6aec837148a8d662de2cc03a85ef62b88c3",
        "pde_loo_predictions": "2e74eeabee73c13803e11d5897e59f550add16b67077ea8455fcc88d3b2db17f"
    },
    "226": {
        "cohort": "6db603c0d210a4c0512a254bbcc7c0608e039844ebe160caccb4f6edb2f6704e",
        "parcels": "994af13cb220ef9a47aa5c2f9ad3574e2753fb9d781393c1d9b7a4a71615249c",
        "labels": "2d2f223ffd016801855c658ba3fd76809137d4f568f35013e8c583ecabb3d780",
        "pca": "40b24573a4ea536102411855b028c11d6e6a630169726005a121d009b8af5881",
        "connectivity": "10e8b1fbe2f7494b8996cf48ca2a662112ea0bc44de18610a52122975c131d02",
        "filtered": "90e4e3e813e6aa1a2b49db8bbb0e6ed2b38e8f82e7b1d7539161d0e749ef7766",
        "curve": "b7969ef518ead129570b37b2900111cae72ae789f5d56dbfc1af47e71f89d14b",
        "graph_indices": "d1a3f6a147dc1648811f792fb3acd0ae9e07bf9951a2a599871d01c2ab75d9fe",
        "graph_indptr": "5d303d4f8b0d838baf4aa59130bd3646be2d21464e7b79b2b9eeadf6ec600d76",
        "graph_weights": "fd6c7119d18f4be2cb37add34bcaf3c6c9adcbe6b790e814f038502bcf4b0912",
        "training_embedding": "54cf9e25aa103ef9b52369ebaee659c1279a172efd1d49b212635a4c858c2814",
        "embedding": "54cf9e25aa103ef9b52369ebaee659c1279a172efd1d49b212635a4c858c2814",
        "smoothed": "b5db9393cfa98e4c599eb290135b7f71d94d2b142a4c4a9fbd96882e386faac4",
        "xgb_surfaces": "46b10a4b665a44dccae936be4ec2235f6d9f8608eb62ba3e8cef1159112c0ec3",
        "pde_coefficients": "105c246e2ac03050345955a1beb770e0c904354012b088486eb697779ea9c431",
        "pde_rounded_10dp": "66ff3ab272c0e69a3a7147d4bbdb4dc1677c1db85ddd5022f885bb3f5a7559dc",
        "splits": "62a194d1ea251ecc1a3d108a2ed29fd622eb96d9158cfa879228f1aa4abcf0a9",
        "all_cv_predictions": "6e1fb565a6141b5036fefb4fa93cf4c243a70cb42cd93213176467f126abff6a",
        "pde_cv_predictions": "497cf1cb86f5f3e44516998175cf8d34077ff80bdcb3093f70885e12d651b803",
        "selected_cv_predictions": "268627cdbdf8a5cc51bee588268b8893a90ef1c122172133a7e6439b3858feb0",
        "all_loo_predictions": "19311fb2a7c6741614c820c4ee4a71a78e9d396085cd1a1f3b3d014f3afbf8d6",
        "pde_loo_predictions": "ac4724547c32883bca39469c14e120c83c141ef03853b5c6f7182cfc8a5e2520"
    }
}
# These are arithmetic profiles, not hyperparameter choices. Numerical
# alternatives are screened on both cohorts, never selected by accuracy.
PROFILES = {
    "strict": ("generic", False, 1),
    "numpy-avx2": ("generic", True, 1),
    "numba-haswell": ("haswell", False, 1),
    "combined-avx2": ("haswell", True, 1),
    "blas-2threads": ("generic", False, 2),
}
COMMON_DISPATCH = {"SSSE3", "SSE41", "POPCNT", "SSE42", "AVX", "F16C", "FMA3", "AVX2"}
REPLICAS = 3

def env_for(profile, cache):
    target, vectorize, threads = PROFILES[profile]
    env = audit.child_env(True)
    # Set the feature string explicitly for the non-generic target, so LLVM
    # uses the Haswell target's feature defaults rather than native detection.
    if target == "haswell":
        env["NUMBA_CPU_FEATURES"] = ""
    env["NUMBA_CPU_NAME"] = target
    if vectorize:
        env["NPY_DISABLE_CPU_FEATURES"] = ",".join(
            k for k in env["NPY_DISABLE_CPU_FEATURES"].split(",") if k not in COMMON_DISPATCH)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["NUMBA_CACHE_DIR"] = str(cache)
    # Keep the independently selected thread counts from the strict launcher.
    return env

def check_profile(profile):
    from numba import config
    target, vectorize, threads = PROFILES[profile]
    meta = audit.environment(False)
    blas = [p for p in meta["threadpools"] if p["internal_api"] == "openblas"]
    if len(blas) < 2 or any(str(p["architecture"]).lower() != "haswell" or
                            p["num_threads"] != threads for p in blas):
        raise RuntimeError(f"Unexpected BLAS configuration: {blas}")
    if any(p["num_threads"] != 1 for p in meta["threadpools"] if p["internal_api"] == "openmp"):
        raise RuntimeError("OpenMP thread count is not one")
    if config.CPU_NAME != target or config.CPU_FEATURES not in ("", None):
        raise RuntimeError(f"Unexpected Numba target/features: {config.CPU_NAME}/{config.CPU_FEATURES}")
    if target == "haswell" and config.CPU_FEATURES != "":
        raise RuntimeError("Haswell feature override not active")
    expected = COMMON_DISPATCH if vectorize else set()
    if set(meta["numpy_dispatchable_active"]) != expected:
        raise RuntimeError(f"Unexpected NumPy dispatch mask: {meta['numpy_dispatchable_active']}")
    meta["numba_features"] = config.CPU_FEATURES
    meta["blas_threads_requested"] = threads
    return meta

def run(args):
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("This calibration applies to Linux x86-64")
    flags = next((line.split(":", 1)[1].split() for line in
                  Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags")), [])
    if not {"avx2", "fma", "f16c", "sse4_2"}.issubset(flags):
        raise RuntimeError("Calibration requires the common Haswell ISA")
    root = args.private_dir.resolve() / str(args.cohort)
    out = args.summary_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, "-u", "-m", "lab.numerical_tuning",
            "--cohort", str(args.cohort), "--private-dir", str(root), "--summary-dir", str(out)]
    # Prep is always strict. Cached parcels are local to the runner, and
    # their hashes must match the previous strict workflow, as must the labels.
    subprocess.run([sys.executable, "-u", "-m", "lab.deterministic_audit",
                    "--mode", "prepare", "--cohort", str(args.cohort),
                    "--private-dir", str(root)], env=env_for("strict", root / "prep-cache"), check=True)
    names = list(PROFILES)
    # Rotate order on each host to reduce order / host-load confounding.
    shift = (int(os.environ["AUDIT_REPLICA"]) - 1) % len(names)
    names = names[shift:] + names[:shift]
    failed = []
    for name in names:
        print(f"CALIBRATION {args.cohort} {name}", flush=True)
        started = time.monotonic()
        result = subprocess.run(base + ["--mode", "calculate", "--profile", name],
                                env=env_for(name, root / ("jit-" + name)))
        if result.returncode:
            failed.append(name)
            continue
        report = out / f"{args.cohort}-{name}.json"
        data = json.loads(report.read_text())
        data["wall_seconds"] = round(time.monotonic() - started, 2)
        report.write_text(json.dumps(data, indent=2))
        print("CALIBRATION_RESULT " + json.dumps(data, separators=(",", ":")), flush=True)
    if failed:
        raise RuntimeError(f"Failed profiles: {failed}")

def compare(root, out):
    reports = {}
    for p in root.rglob("*.json"):
        r = json.loads(p.read_text())
        if r.get("protocol") == "strict-x64-arithmetic-v1":
            key = (str(r["cohort_option"]), r["profile"], str(r["replica"]))
            if key in reports:
                raise RuntimeError(f"Duplicate report: {key}")
            reports[key] = r
    summary = {}
    for cohort, reference in REFERENCE_HASHES.items():
        summary[cohort] = {}
        for profile in PROFILES:
            rs = [reports[(cohort, profile, str(replica))]
                  for replica in range(1, REPLICAS + 1)
                  if (cohort, profile, str(replica)) in reports]
            cpus = sorted({r["environment"]["cpu"] for r in rs})
            complete = len(rs) == REPLICAS
            matches = {key: bool(rs) and len({r["hashes"][key] for r in rs}) == 1
                       for key in audit.STAGES}
            versus_ref = {key: bool(rs) and all(r["hashes"][key] == reference[key] for r in rs)
                          for key in audit.STAGES}
            pred_keys = [k for k in audit.STAGES if k.endswith("_predictions")]
            pairs = [r["elapsed_seconds"] / reports[(cohort, "strict", str(r["replica"]))]["elapsed_seconds"]
                     for r in rs if (cohort, "strict", str(r["replica"])) in reports]
            eligible = complete and len(cpus) >= 2 and all(matches.values()) and all(versus_ref.values())
            summary[cohort][profile] = {
                "runs": len(rs), "cpu_models": cpus, "complete": complete,
                "cross_cpu_stage_matches": matches, "reference_stage_matches": versus_ref,
                "cross_cpu_exact": complete and len(cpus) >= 2 and all(matches.values()),
                "reference_exact": complete and all(versus_ref.values()),
                "predictions_match_reference": complete and all(versus_ref[k] for k in pred_keys),
                "first_reference_difference": next((k for k in audit.STAGES if not versus_ref[k]), None),
                "first_cross_cpu_difference": next((k for k in audit.STAGES if not matches[k]), None),
                "eligible": eligible,
                "paired_runtime_ratio": statistics.median(pairs) if pairs else None,
                "median_compute_seconds": statistics.median(r["elapsed_seconds"] for r in rs) if rs else None,
                "rows": [{"replica": r["replica"], "CPU": r["environment"]["cpu"],
                          "n": r["subjects"], "scores": r["scores"], "seconds": r["elapsed_seconds"],
                          "wall_seconds": r.get("wall_seconds"), "zero_pde_pairs": r["zero_pde_pairs"],
                          "environment": r["environment"]} for r in rs],
            }
    # Only accelerate the established computation if every stage on both
    # cohorts matches byte-for-byte and the median paired timing improves by
    # at least 5% on both. Never rank configurations by classification scores.
    strict_valid = all(summary[c]["strict"]["eligible"] for c in summary)
    candidates = [p for p in PROFILES if p != "strict" and all(
        summary[c][p]["eligible"] and summary[c][p]["paired_runtime_ratio"] <= .95
        for c in summary)]
    recommended = (min(candidates, key=lambda p: sum(summary[c][p]["paired_runtime_ratio"] for c in summary))
                   if candidates else "strict") if strict_valid else None
    result = {"protocol": "numerical-profile-calibration-v1", "recommended_profile": recommended,
              "reference_run": 50990195992, "selection": "Exact equality and paired speed only",
              "strict_baseline_verified": strict_valid, "cohorts": summary}
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(result, indent=2))
    lines = ["# Numerical profile calibration", "",
             "Independent public ADHD-200 derivative parcels (strict preparation); not the private historical CanICA study.",
             "Fresh JIT cache per profile; elapsed compute includes compilation; paired time excludes data download.",
             f"Recommendation: **{recommended or 'inconclusive — strict baseline or CPU diversity not verified'}**.",
             "A candidate must match all 22 fingerprints against the established strict baseline on both cohorts and improve median paired runtime by at least 5% on both.",
             ""]
    for cohort, profiles in summary.items():
        lines += [f"## {'Public 40' if cohort == '40' else 'Public NYU'}", "",
                  "| Profile | Runs / CPU models | Cross-CPU exact | Reference exact | Prediction match | Median seconds | Paired runtime | First reference difference | PDE CV by replica | PDE LOO |",
                  "|---|---:|---|---|---|---:|---:|---|---|---|"]
        for name, row in profiles.items():
            runtime = f"{row['median_compute_seconds']:.2f}" if row["median_compute_seconds"] is not None else "—"
            ratio = f"{row['paired_runtime_ratio']:.3f}x" if row["paired_runtime_ratio"] is not None else "—"
            cv = ", ".join(f"{r['scores']['pde']['mean']:.2f}%" for r in row["rows"])
            loo = ", ".join(f"{r['scores']['pde']['loo']:.2f}%" for r in row["rows"])
            lines.append(f"| {name} | {row['runs']} / {len(row['cpu_models'])} | {row['cross_cpu_exact']} | {row['reference_exact']} | {row['predictions_match_reference']} | {runtime} | {ratio} | {row['first_reference_difference'] or 'none'} | {cv} | {loo} |")
        lines += ["", "CPU models: " + "; ".join(profiles["strict"]["cpu_models"]), ""]
    (out / "calibration.md").write_text("\n".join(lines), encoding="utf-8")
    print("CALIBRATION_SUMMARY " + json.dumps(result, separators=(",", ":")), flush=True)
    if not strict_valid:
        raise RuntimeError("Strict preset or CPU diversity not reproduced for both cohorts")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("run", "calculate", "compare"), default="run")
    ap.add_argument("--cohort", type=int, choices=(40, 226), default=40)
    ap.add_argument("--profile", choices=tuple(PROFILES), default="strict")
    ap.add_argument("--private-dir", type=Path, default=Path("calibration-private"))
    ap.add_argument("--summary-dir", type=Path, default=Path("calibration-results"))
    args = ap.parse_args()
    if args.mode == "run":
        run(args)
    elif args.mode == "calculate":
        audit.calculate(args.cohort, args.private_dir, args.summary_dir, args.profile,
                        environment_check=lambda: check_profile(args.profile), fixed_curve=True)
    else:
        compare(args.private_dir, args.summary_dir)

if __name__ == "__main__":
    main()
