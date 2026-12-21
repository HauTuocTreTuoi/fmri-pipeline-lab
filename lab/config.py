"""Server-side validation and local reference-data discovery."""
import hashlib
import json
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".study"
RUNS = ROOT / "runs"

# Checksums of the two original local distributions and the five data files.
PACKS = {
    "fMRI_Pipeline_Lab.zip": "bffe26a664eb384eecaa51fa9f2ce0333b29eb387fad2b6709d9941dd6fe850c",
    "fMRI_Pipeline_Lab_Windows_Offline.zip": "99683adc35bf0bcf1b1858f9f89c9ced8adf8749e02157631d3e9e5d7bb1211d",
}
HASHES = {
    "roi_40.npz": "8f8889e9b157cbd100beca198dc17150232f8e1f5ee5cdd7adfe3cf5ceac6e24",
    "roi_226.npz": "77a78336bc319b75d8df0160f62aea18a6abc923ec54328899cb13f7b2363da4",
    "paper_40.npz": "2ad4c66da269efaaf5f08548e4555e94061bddf88c3778db75eb973ad15c4612",
    "features_40.npz": "36df211d1eb5c71a6bb7f66665ba840d27dbef5ae2ad439dc9a101c5e768659c",
    "features_226.npz": "715b55374ceffd97965db94b44bcfc8f16110d1a0fbef3f9ded3a23dac29a32a",
}
STUDY_CODE = {
    "PDE_FIND.py": "75855f2534afdf42167b9fa0a0d1668157ad184647cb787fbe92391925eacaad",
    "core40.py": "dcaf18daf5ef5edd0dc07a0042eb80a85bb42c53babfc160f143ce9c1604e629",
    "corenyu.py": "d99a88d40867f51ce768c73e50926bc1fc4a3528e25326f1ea248b0747b3887c",
}

DEFAULTS = dict(cohort=40, mode="roi", neighbors=31, distance=0.1, seed=42,
                cutoff=0.1136, cost=2.5, selection="within", folds=5,
                repeats=1, splitSeed=0, shuffle=False, terms="pair", kernel="rbf")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def checked_file(path, expected):
    return path.is_file() and digest(path) == expected


def discover():
    """Copy only allowlisted, hash-verified files. Never unpack arbitrary paths."""
    DATA.mkdir(exist_ok=True)
    requested = {"data/" + k: v for k, v in HASHES.items()}
    requested.update({"engine/" + k: v for k, v in STUDY_CODE.items()})
    missing = {name: sha for name, sha in requested.items()
               if not checked_file(DATA / name, sha)}

    def accept(name, payload):
        if hashlib.sha256(payload).hexdigest() != missing[name]:
            return
        target = DATA / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(payload)
        del missing[name]

    for parent in (ROOT, ROOT.parent, Path.home() / "Downloads"):
        if not missing:
            break
        for folder in (parent / "fMRI_Pipeline_Lab", parent / "local", ROOT):
            for name in list(missing):
                p = folder / name
                if p.is_file() and p.stat().st_size < 10_000_000:
                    accept(name, p.read_bytes())
        for fname in PACKS:
            if not missing:
                break
            archive = parent / fname
            if not archive.is_file():
                continue
            try:
                with zipfile.ZipFile(archive) as z:
                    for name in list(missing):
                        try:
                            file = z.getinfo("fMRI_Pipeline_Lab/" + name)
                            if file.file_size < 10_000_000:
                                accept(name, z.read(file))
                        except KeyError:
                            continue
            except (OSError, zipfile.BadZipFile, RuntimeError):
                continue
    return {"files": [name for name in HASHES if "data/" + name not in missing],
            "studyCode": all("engine/" + k not in missing for k in STUDY_CODE)}


def validate(raw):
    if not isinstance(raw, dict) or set(raw) - DEFAULTS.keys():
        raise ValueError("Unexpected experiment option.")
    c = {**DEFAULTS, **raw}
    for k, choices in dict(cohort=[40, 226], mode=["roi","paper","saved","paper_saved","scans","demo","public"],
                           selection=["off","benchmark","within"], terms=["pair","six"],
                           kernel=["rbf","linear"], folds=[3,5,10]).items():
        if c[k] not in choices:
            raise ValueError("Invalid " + k)
    for k, lo, hi in [("neighbors",5,100), ("seed",0,999999), ("splitSeed",0,999999),
                      ("repeats",1,200), ("cohort",40,226), ("folds",3,10)]:
        if type(c[k]) is not int or not lo <= c[k] <= hi:
            raise ValueError(f"{k} must be an integer from {lo} to {hi}.")
    for k, lo, hi in [("distance",0,1), ("cutoff",.03,.49), ("cost",.01,100)]:
        if type(c[k]) not in (float,int) or not lo <= c[k] <= hi:
            raise ValueError(f"{k} must be between {lo} and {hi}.")
    if type(c["shuffle"]) is not bool or (not c["shuffle"] and c["repeats"] != 1):
        raise ValueError("Repeats require shuffled folds.")
    if c["cohort"] == 226 and c["mode"] not in ("roi","saved","public"):
        raise ValueError("NYU requires public derivatives or the local regional or feature checkpoint.")
    if c["selection"] == "within" and c["repeats"] > 10:
        raise ValueError("Choose at most 10 repeats for training-fold selection.")
    return c
