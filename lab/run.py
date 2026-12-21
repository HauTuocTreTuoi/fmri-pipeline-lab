"""One subprocess per run so cancelling a job also stops numerical work."""
import csv
import hashlib
import importlib.metadata
import platform
import sys
import time
import traceback
import zipfile
from .config import DATA, RUNS, HASHES, checked_file, discover, read, write, validate


def checkpoint(name):
    path = DATA / "data" / name
    if not checked_file(path, HASHES[name]):
        raise ValueError(f"Missing or modified {name}. Add the original study ZIP and rescan.")
    return path


def run(folder, settings, update):
    import numpy as np
    from threadpoolctl import threadpool_info
    from nilearn.connectome import ConnectivityMeasure
    from .model import synthetic, public_scans, surfaces, embed
    from .evaluate import classify
    c = validate(settings)
    start = time.monotonic()
    n, mode = c["cohort"], c["mode"]
    update(1, "Checking local study files")
    ready = discover()
    verified = ready["studyCode"] and mode not in ("demo", "public")
    b, tiles, source, manifest = None, None, {}, {}
    if mode in ("roi", "scans", "demo", "public"):
        if mode == "roi":
            name = f"roi_{n}.npz"
            with np.load(checkpoint(name), allow_pickle=False) as d:
                b = [d[f"v{i}"] for i in range(n)]
                y = d["y"]
            source[name] = HASHES[name]
        elif mode == "scans":
            b, y = public_scans(update)
        elif mode == "public":
            from .public_data import public_regions
            b, y, manifest = public_regions(n, update)
            source["public_fmriprep"] = manifest["dataset_fingerprint"]
            n = len(y)
        else:
            b, y = synthetic()
        update(16, "Computing regional connectivity")
        lengths = np.array(list(map(len, b)))
        cbc = ConnectivityMeasure(kind="correlation", vectorize=True).fit_transform(b)
        embedding, smoothed = embed(b, c, update)
    else:
        name = "paper_40.npz" if mode.startswith("paper") else f"features_{n}.npz"
        source[name] = HASHES[name]
        with np.load(checkpoint(name), allow_pickle=False) as d:
            y, cbc, lengths = d["y"], d["cbc"], d["lengths"].astype(int)
            ends = np.cumsum(lengths)[:-1]
            embedding = np.split(d["embedding"], ends)
            smoothed = np.split(d["smoothed"], ends)
            pde = d["pde"]
            if n == 40:
                pde = pde[:, [0, 1, 3, 5, 2, 4]]
    if mode in ("saved", "paper_saved"):
        solver = "Checkpoint coefficients"
    else:
        solver = "Local study solver" if verified else "Independent solver"
        pde, tiles = surfaces(smoothed, n, verified, folder, update)
    y = np.asarray(y).ravel().astype(int)
    if np.min(np.bincount(y, minlength=2)) < c["folds"]:
        raise ValueError("Too few participants per class for the chosen number of folds.")
    pde = np.asarray(pde).real.astype(float)
    if (len(y) != n or set(y) != {0, 1} or pde.shape != (n, 6) or
            cbc.shape != (n, 210) or not all(np.isfinite(x).all() for x in [cbc, pde])):
        raise ValueError("Expected two classes, 210 connectivity entries and six finite PDE terms.")
    result = classify(cbc, pde, y, c, update)
    update(98, "Writing charts and private exports")
    np.savez_compressed(folder / "output.npz", pde=pde, cbc=cbc, y=y, lengths=lengths,
                        embedding=np.vstack(embedding), smoothed=np.vstack(smoothed))
    with (folder / "predictions.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        keys = list(result["branches"])
        w.writerow(["repeat", "subject_index", "label", *keys])
        for r in range(c["repeats"]):
            for i in range(n):
                w.writerow([r+1, i+1, y[i], *[result["branches"][k]["predictions"][r][i] for k in keys]])
    with (folder / "coefficients.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["subject_index", "constant", "u", "ux", "u_ux", "uxx", "u_uxx"])
        for i, row in enumerate(pde):
            w.writerow([i+1, *row])
    versions = {key: importlib.metadata.version(key) for key in
                ("numpy", "scipy", "nilearn", "scikit-learn", "umap-learn", "numba")}
    import xgboost
    versions["xgboost"] = xgboost.__version__
    env = {"python": platform.python_version(), "os": platform.system(),
           "machine": platform.machine(), "libraries": versions,
           "threadpools": [{k: info.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
                           for info in threadpool_info()]}
    fingerprint = hashlib.sha256()
    if b is not None:
        for block in b:
            fingerprint.update(np.ascontiguousarray(block, dtype="<f8").tobytes())
    else:
        fingerprint.update(source[name].encode("ascii"))
    result.update(inputDigest=fingerprint.hexdigest(), sourceManifest=manifest, settings=c, solver=solver, checksums=source, environment=env,
                  id=folder.name, lengths=lengths.tolist(), labels=y.tolist(),
                  coefficients=pde.tolist(), elapsed=round(time.monotonic()-start, 2))
    write(folder / "report.json", result)
    views = folder / "views"
    views.mkdir(exist_ok=True)
    for i in range(n):
        sample = dict(embedding=embedding[i].round(5).tolist(), smooth=smoothed[i].round(5).tolist(),
                      connection=cbc[i].tolist(), tile=None if tiles is None else tiles[i].round(5).tolist(),
                      signals=None if b is None else b[i].round(5).tolist())
        write(views / f"{i}.json", sample)
    with zipfile.ZipFile(folder / "results.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for filename in ("predictions.csv", "coefficients.csv", "report.json", "output.npz"):
            z.write(folder / filename, filename)
    return result


def main():
    folder = RUNS / sys.argv[1]

    def update(percent, message, state="running"):
        write(folder / "state.json", dict(percent=percent, message=message, state=state))

    try:
        run(folder, read(folder / "settings.json"), update)
        update(100, "Results ready", "complete")
    except Exception as exc:
        traceback.print_exc()
        update(0, f"{type(exc).__name__} · {str(exc)[:300]}", "failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
