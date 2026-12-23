"""Matched-input real fMRI UMAP audit; no participant data leave a runner.

Run on the reference branch with its pinned dependencies. We prepare and
FFT-filter once per host in the previously tested strict x64 environment, then
apply native and strict UMAP to the saved identical float32 matrix. The raw
plot is the actual fit-then-transform embedding used downstream by the 40
workflow. Density bins containing fewer than three frames are suppressed.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from lab.deterministic_audit import child_env, dg, environment, prepare, REFERENCE
from lab.config import DEFAULTS

COHORT = 40
SETTINGS = {"n_neighbors": 31, "min_dist": 0.1, "random_state": 42,
            "n_components": 2, "n_jobs": 1, "metric": "euclidean"}
PROTOCOL = "real-fmri-matched-umap-v1"
BINS = 64


def input_stage(root):
    import numpy as np
    from sklearn.decomposition import PCA
    from lab.model import lowpass
    prepare(COHORT, root)
    with np.load(root / "parcels.npz", allow_pickle=False) as f:
        parcels, lengths = f["parcels"], f["lengths"]
    z = PCA(n_components=20, svd_solver="full").fit_transform(parcels).astype(np.float32)
    c = dict(DEFAULTS, cohort=COHORT)
    filtered = np.ascontiguousarray(np.vstack([lowpass(x, c) for x in
        np.split(z, np.cumsum(lengths)[:-1])]), dtype=np.float32)
    if not np.isfinite(filtered).all() or filtered.shape != (int(lengths.sum()), 20):
        raise ValueError("Invalid filtered data")
    np.savez(root / "filtered.npz", x=filtered, lengths=lengths)
    print("Exact filtered input:", dg(filtered), "shape:", filtered.shape, flush=True)


def fit_stage(root, profile):
    import numpy as np
    from umap import UMAP
    with np.load(root / "filtered.npz", allow_pickle=False) as f:
        x, lengths = f["x"], f["lengths"]
    input_hash = dg(x)
    strict = profile == "strict"
    md = environment(strict)
    settings = dict(SETTINGS)
    if strict:
        settings.update(a=REFERENCE[0], b=REFERENCE[1])
    model = UMAP(**settings).fit(x)
    embedding = np.ascontiguousarray(np.vstack([
        model.transform(a) for a in np.split(x, np.cumsum(lengths)[:-1])
    ]), dtype=np.float32)
    if embedding.shape != (len(x), 2) or not np.isfinite(embedding).all():
        raise ValueError("Invalid UMAP embedding")
    if dg(x) != input_hash:
        raise RuntimeError("Input changed during fitting")
    np.save(root / (profile + ".npy"), embedding, allow_pickle=False)
    md.update({"input_sha256": input_hash, "embedding_sha256": dg(embedding),
        "fit_embedding_sha256": dg(model.embedding_),
        "graph_indices_sha256": dg(model.graph_.indices),
        "graph_indptr_sha256": dg(model.graph_.indptr),
        "graph_weights_sha256": dg(model.graph_.data),
        "curve_ab": [float(model._a), float(model._b)], "profile": profile})
    (root / (profile + ".json")).write_text(json.dumps(md, indent=2))
    print(profile, md["cpu"], "input", input_hash, "embedding", md["embedding_sha256"], flush=True)


def density(e, lo, hi):
    import numpy as np
    g = np.histogram2d(e[:, 0], e[:, 1], bins=BINS,
                       range=[[lo, hi], [lo, hi]])[0].astype(int)
    # Aggregate disclosure only: suppress sparse bins.
    inside = int(g.sum())
    g[g < 3] = 0
    return {"bins": g.tolist(), "inside": inside, "visible_frames": int(g.sum())}


def summarize(root, output):
    import numpy as np
    from scipy.stats import spearmanr
    a, b = [np.load(root / (p + ".npy"), allow_pickle=False).astype(np.float64)
            for p in ("strict", "native")]
    s, n = [json.loads((root / (p + ".json")).read_text()) for p in ("strict", "native")]
    if s["input_sha256"] != n["input_sha256"] or a.shape != b.shape:
        raise ValueError("Within-host input mismatch")
    # Align native to its strict reference by translation + orthogonal transform
    # (including reflection), WITHOUT allowing a scale adjustment.
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(bc.T @ ac)
    aligned = bc @ (u @ vt) + a.mean(0)
    raw = float(np.sqrt(np.mean(np.sum((b - a) ** 2, axis=1))))
    rmse = float(np.sqrt(np.mean(np.sum((aligned - a) ** 2, axis=1))))
    rng = np.random.default_rng(8)
    i, j = rng.integers(0, len(a), (2, 50000))
    keep = i != j
    i, j = i[keep], j[keep]
    da, db = [np.linalg.norm(x[i] - x[j], axis=1) for x in (a, b)]
    # Hash a rounded distance sample: no matched distances or individual data leave runner.
    def dist_summary(d):
        return {"quantiles_10_50_90": np.quantile(d, [.1, .5, .9]).tolist(),
            "rounded_distance_sha256": dg(np.round(d, 3))}
    # A common plotting extent is defined exclusively by strict reference.
    # 50% padding accommodates native displacement; counts outside are reported.
    lo = float(np.floor(a.min() - max(3, .5 * np.ptp(a))))
    hi = float(np.ceil(a.max() + max(3, .5 * np.ptp(a))))
    manifest = json.loads((root / "manifest.json").read_text())
    report = {"protocol": PROTOCOL, "replica": os.environ.get("AUDIT_REPLICA", "local"),
        "source": manifest["source"], "dataset_fingerprint": manifest["dataset_fingerprint"],
        "subjects": manifest["eligible_subjects"], "frames": len(a),
        "settings": SETTINGS, "filter_cutoff": .1136, "strict": s, "native": n,
        "raw_rmse_to_strict": raw, "aligned_rmse_to_strict": rmse,
        "distance_rank_correlation_to_strict": float(spearmanr(da, db).statistic),
        "strict_distance_summary": dist_summary(da), "native_distance_summary": dist_summary(db),
        "density_range": [lo, hi], "density_bins": BINS,
        "strict_density": density(a, lo, hi),
        "native_raw_density": density(b, lo, hi),
        "native_aligned_density": density(aligned, lo, hi),
        "privacy": "Only pooled, thresholded counts, hashes and aggregate metrics. No individual coordinates, labels or subject identifiers."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    compact = {k: report[k] for k in ("replica", "dataset_fingerprint", "frames",
        "raw_rmse_to_strict", "aligned_rmse_to_strict", "distance_rank_correlation_to_strict")}
    compact.update(cpu=n["cpu"], input_sha256=n["input_sha256"], native_embedding_sha256=n["embedding_sha256"],
                   strict_embedding_sha256=s["embedding_sha256"])
    print("UMAP_VISUALIZATION " + json.dumps(compact), flush=True)


def launch(root, output):
    root.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, "-u", "-m", "lab.umap_visualization", "--private-dir", str(root),
            "--output", str(output)]
    for stage, env, extra in [("prepare", child_env(True), []),
        ("fit", child_env(True), ["--profile", "strict"]),
        ("fit", child_env(False), ["--profile", "native"]),
        ("summarize", child_env(True), [])]:
        subprocess.run(base + ["--stage", stage, *extra], env=env, check=True)


def compare(root, output):
    import itertools
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    reports = sorted([json.loads(p.read_text()) for p in root.rglob("report.json")],
                     key=lambda x: x["replica"])
    reports = [r for r in reports if r.get("protocol") == PROTOCOL]
    output.mkdir(parents=True, exist_ok=True)
    def matched(a,b):
        return (a["dataset_fingerprint"] == b["dataset_fingerprint"]
            and a["native"]["input_sha256"] == b["native"]["input_sha256"]
            and a["strict"]["embedding_sha256"] == b["strict"]["embedding_sha256"]
            and a["density_range"] == b["density_range"])
    all_pairs = []
    eligible = []
    for a,b in itertools.combinations(reports, 2):
        row = {"a":a["replica"], "b":b["replica"],
            "same_dataset":a["dataset_fingerprint"]==b["dataset_fingerprint"],
            "same_input":a["native"]["input_sha256"]==b["native"]["input_sha256"],
            "same_strict_reference":a["strict"]["embedding_sha256"]==b["strict"]["embedding_sha256"],
            "different_cpu_models":a["native"]["cpu"] != b["native"]["cpu"],
            "same_native_embedding":a["native"]["embedding_sha256"]==b["native"]["embedding_sha256"],
            "same_native_distance_digest":a["native_distance_summary"]["rounded_distance_sha256"]==
                b["native_distance_summary"]["rounded_distance_sha256"]}
        all_pairs.append(row)
        if matched(a, b) and row["different_cpu_models"]:
            eligible.append((a, b, row))
    # Prefer an actual discrepancy for a teaching exhibit; publish every pair
    # including agreeing pairs, so selection is transparent.
    eligible.sort(key=lambda x:(x[2]["same_native_embedding"],x[0]["replica"],x[1]["replica"]))
    comparison = {"protocol": PROTOCOL, "all_pairs": all_pairs, "hosts": [
        {k:v for k,v in r.items() if not k.endswith("_density")} for r in reports],
        "selected_pair": eligible[0][2] if eligible else None}
    (output/"comparison.json").write_text(json.dumps(comparison, indent=2))
    lines = ["# Same real fMRI input, different UMAP environments", "",
        "This is a new, matched-input **public ADHD-200 fMRIPrep** experiment, not the archived 40-person CanICA study.", "",
        "Data: 40 balanced participants selected by the existing public loader, 100 Schaefer parcels projected to 20 PCA signals, FFT filtered in the strict reference environment. "
        "Each native UMAP fit receives the exact same ordered float32 input if its SHA-256 matches. Seed 42, 31 neighbors, minimum distance 0.1, one thread; fit pooled frames then transform participants as the public 40 workflow does.", "",
        "The strict arm uses the previously verified generic Numba / Haswell OpenBLAS profile with optional NumPy dispatch disabled and fixed UMAP curve constants. Native arms use normal CPU dispatch with the same public UMAP hyperparameters. GitHub-hosted CPU assignment is uncontrolled.", "",
        "| Replica | Physical CPU model reported by runner | Frames | Native map hash (first 12) | Aligned RMS displacement vs strict | Distance-rank correlation vs strict |",
        "|---|---|---:|---|---:|---:|"]
    for r in reports:
        lines.append(f"| {r['replica']} | {r['native']['cpu']} | {r['frames']} | {r['native']['embedding_sha256'][:12]} | {r['aligned_rmse_to_strict']:.4f} | {r['distance_rank_correlation_to_strict']:.5f} |")
    lines += ["", "All pairwise outcomes are in [comparison.json](comparison.json). Native parameter curve values, exact input hashes, graph fingerprints, package and threadpool metadata are included.", ""]
    if not eligible:
        lines += ["**No verified pair of different CPU models with identical input and strict reference was available in this run.** No cross-CPU figure is claimed. Rerun on different allocations."]
    else:
        a,b,row = eligible[0]
        lines += ["## Matched pair", "",
            f"**{a['native']['cpu']}** versus **{b['native']['cpu']}**. {a['subjects']} people, {a['frames']:,} pooled frames per map.",
            f"Input SHA-256: \`{a['native']['input_sha256']}\` (equal). Strict embedding SHA-256: \`{a['strict']['embedding_sha256']}\` (equal).",
            f"Native embedding fingerprints {'match exactly' if row['same_native_embedding'] else 'differ'}. Rotation/translation-invariant rounded pair-distance fingerprints {'match' if row['same_native_distance_digest'] else 'differ'}.", "",
            "![Measured UMAP density comparison](umap_cpu_comparison.png)", "",
            "The top panels show unmodified native coordinates plotted against the same axes. The bottom panels are aligned to the **same strict reference**, removing translation and rotation/reflection, but not scaling. "
            "A nonzero aligned displacement or changed sampled distance ordering indicates a difference beyond simple position/orientation. Both native panels were computed from real fMRI-derived signals, not simulations, and no points have been deliberately moved except in the bottom alignment panels.", "",
            "Density images contain pooled binned counts; cells containing fewer than three frames are omitted. They reveal no subject, diagnosis, time index or per-frame coordinates. A visible difference is evidence of environment sensitivity, not proof of a CPU-only cause: libraries, compiler dispatch and arithmetic can contribute. The result is a numerical audit, not an estimate of clinical prediction accuracy.", "",
            "The selected pair is the lexicographically first differing matched pair of distinct CPU models if such a pair exists; all other pairs (including agreement) are reported to avoid hiding outcomes."]
        lo,hi = a["density_range"]
        # Crop both rows jointly to the occupied density bounding box, retaining
        # identical bin size, origin, limits and color scale.
        panels = [a["native_raw_density"], b["native_raw_density"],
                  a["native_aligned_density"], b["native_aligned_density"]]
        grids = [np.asarray(x["bins"]).T for x in panels]
        z = np.stack(grids)
        nz = np.argwhere(z.max(0)>0)
        if len(nz):
            ymin,xmin = np.maximum(nz.min(0)-2,0)
            ymax,xmax = np.minimum(nz.max(0)+3,BINS)
            delta=(hi-lo)/BINS
            xlim=(lo+xmin*delta, lo+xmax*delta)
            ylim=(lo+ymin*delta, lo+ymax*delta)
        else: xlim=ylim=(lo,hi)
        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
        fig,axes=plt.subplots(2,2,figsize=(10.8,8.7),constrained_layout=True)
        cpu=[a["native"]["cpu"], b["native"]["cpu"]]
        titles=[("A. Native — "+cpu[0]),("B. Native — "+cpu[1]),
                ("C. A aligned to strict reference"),("D. B aligned to strict reference")]
        norm=PowerNorm(gamma=.55,vmin=0,vmax=max(3,int(z.max())))
        for ax,g,title,pan in zip(axes.flat,grids,titles,panels):
            im=ax.imshow(np.ma.masked_equal(g,0),origin="lower",extent=(lo,hi,lo,hi),
                cmap="Greys",norm=norm,interpolation="nearest",aspect="equal")
            ax.set(xlim=xlim,ylim=ylim,xlabel="UMAP coordinate 1",ylabel="UMAP coordinate 2")
            ax.set_title(title,loc="left",fontsize=9.0,fontweight="bold",pad=9)
            ax.text(.02,.02,f"{pan['visible_frames']:,} frames in displayed bins", transform=ax.transAxes,
                fontsize=8,ha="left",va="bottom",bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
        fig.colorbar(im,ax=axes,shrink=.75,label="Pooled frames per bin (≥3)")
        fig.suptitle(f"Same filtered fMRI input: {a['subjects']} participants, {a['frames']:,} frames\n"
            "Native maps above; rotation/reflection-aligned maps below",fontweight="bold",fontsize=14)
        fig.savefig(output/"umap_cpu_comparison.png",dpi=190,facecolor="white")
        plt.close(fig)
    (output/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("launch","prepare","fit","summarize","compare"), default="launch")
    parser.add_argument("--private-dir", type=Path, default=Path("private-umap"))
    parser.add_argument("--output", type=Path, default=Path("umap-results"))
    parser.add_argument("--profile", choices=("native","strict"), default="native")
    args=parser.parse_args()
    root, out = args.private_dir.resolve(), args.output.resolve()
    if args.stage=="launch": launch(root,out)
    elif args.stage=="prepare": input_stage(root)
    elif args.stage=="fit": fit_stage(root,args.profile)
    elif args.stage=="summarize": summarize(root,out)
    else: compare(root,out)


if __name__=="__main__":
    main()
