"""Command-line entry point shared by GitHub Actions and the Colab notebook."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import secrets
import sys
import time
import traceback

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

from .config import RUNS, validate, write

MODES = ("demo", "public", "scans", "roi", "saved", "paper", "paper_saved")
LABELS = {
    "demo": "Simulated signals (software test only)",
    "public": "Public ADHD-200 derivatives (new experiment)",
    "scans": "Nilearn ADHD-40 preprocessed scans",
    "roi": "Verified historical regional time series",
    "saved": "Verified historical Windows features",
    "paper": "Verified historical paper embedding",
    "paper_saved": "Verified historical paper features",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=MODES, default="public")
    parser.add_argument("--cohort", type=int, choices=[40, 226], default=40)
    parser.add_argument("--selection", choices=["within", "off", "benchmark"], default="within")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--folds", type=int, choices=[3, 5, 10], default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--neighbors", type=int, default=31)
    parser.add_argument("--distance", type=float, default=.1)
    parser.add_argument("--cutoff", type=float, default=.1136)
    parser.add_argument("--cost", type=float, default=2.5)
    parser.add_argument("--terms", choices=["pair","six"], default="pair")
    parser.add_argument("--kernel", choices=["rbf","linear"], default="rbf")
    parser.add_argument("--summary-dir", type=Path, help="Write aggregate-only files for sharing.")
    args = parser.parse_args()
    c = validate(dict(cohort=args.cohort, mode=args.source, selection=args.selection,
        repeats=args.repeats, folds=args.folds, shuffle=args.repeats > 1 or args.cohort == 226,
        seed=args.seed, splitSeed=args.split_seed, neighbors=args.neighbors, distance=args.distance,
        cutoff=args.cutoff, cost=args.cost, terms=args.terms, kernel=args.kernel))
    folder = RUNS / (time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))
    folder.mkdir(parents=True)
    target = args.summary_dir
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)
    status = dict(source=LABELS[c["mode"]], settings=c, status="running",
                  platform=platform.system())
    stage = [0]
    out = sys.stdout

    def publish():
        if target is None:
            return
        write(target / "summary.json", status)
        s = ["# fMRI Pipeline Lab", "", "**" + status["source"] + "**", "",
             f"Platform: {status['platform']} · {status['status']}",
             "", f"Cohort option: {c['cohort']} · {c['folds']} folds × {c['repeats']} repeats"]
        if status.get("subjects") is not None:
            s += [f"Participants: {status['subjects']} · ADHD: {status['adhd']} · controls: {status['subjects']-status['adhd']}",
                  f"Total frames: {status['frames']} · Solver: {status['solver']}","",
                  "| Model | Mean accuracy | Balanced | Leave-one-out |","| --- | ---: | ---: | ---: |"]
            for key, values in status["scores"].items():
                fmt = lambda x: "—" if x is None else "%.2f%%" % x
                s += ["| " + key + " | " + " | ".join(fmt(values[k]) for k in ("mean","balancedMean","loo"))+" |"]
        if status.get("error"):
            s += ["", status["error"]]
        s += ["", "The JSON summary records settings, runtime libraries, input and split fingerprints for comparison.", "", "Public derivative results are separate from the archived study. Group-level feature learning can use all subjects. Historical global selection uses held-out labels. Research and teaching only.",
              "", "This summary omits all participant-level arrays, labels and predictions."]
        (target / "summary.md").write_text("\n".join(s)+"\n", encoding="utf-8")

    def update(percent, message):
        if percent in (1, 2, 3, 15, 16) or percent // 5 != stage[0] // 5:
            # In a public job, avoid filenames, URLs and participant information.
            print(f"Progress: {percent}%", file=out, flush=True)
        stage[0] = percent
        write(folder / "state.json", dict(state="running", percent=percent, message=message))

    write(folder / "settings.json", c)
    publish()
    try:
        from .run import run
        with (folder / "run.log").open("w", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                r = run(folder, c, update)
        status.update(status="completed", subjects=len(r["labels"]), adhd=sum(r["labels"]),
                      frames=sum(r["lengths"]), solver=r["solver"], elapsed=r["elapsed"],
                      environment=r["environment"], source_manifest=r.get("sourceManifest", {}),
                      input_digest=r["inputDigest"], split_digest=r["splitDigest"],
                      scores={k: {a: v[a] for a in ("mean","balancedMean","loo")}
                              for k,v in r["branches"].items()})
        write(folder / "state.json", dict(state="complete", percent=100, message="Results ready"))
        publish()
        print(json.dumps(status, allow_nan=False), flush=True)
        if target is None:
            print("Private export:", folder / "results.zip")
        return 0
    except Exception as exc:
        with (folder / "run.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        msg = ("The public dataset source was unavailable or returned an invalid file. "
               "Use the verified local checkpoint or try again later."
               if c["mode"] in ("public","scans") and stage[0] < 16 else
               f"The experiment stopped at {stage[0]}% ({type(exc).__name__}).")
        trace = traceback.extract_tb(exc.__traceback__)
        # Report only safe Python locations and a fixed internal error message.
        diagnostic = {"type": type(exc).__name__, "stage": stage[0],
                      "location": [(Path(t.filename).name, t.name, t.lineno) for t in trace[-4:]]}
        if trace and Path(trace[-1].filename).name == "public_data.py" and type(exc) is ValueError:
            diagnostic["detail"] = str(exc)[:250]
        status.update(status="failed", error=msg, diagnostic=diagnostic)
        write(folder / "state.json", dict(state="failed", percent=stage[0], message=msg))
        publish()
        print(msg, flush=True)
        print("DIAGNOSTIC", json.dumps(diagnostic), flush=True)
        if target is None:
            print("Private log:", folder / "run.log")
        return 1


if __name__ == "__main__":
    sys.exit(main())
