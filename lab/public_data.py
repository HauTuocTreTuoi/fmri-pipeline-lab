"""Public ADHD-200 fMRIPrep CIFTI derivatives, independently reproduced.

No historical study records are bundled. The public mode is a *new*
experiment: Schaefer cortical parcel averages and group PCA yield 20
signals. It is deliberately distinct from the original CanICA checkpoints.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import time
import urllib.parse
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET

S3 = "https://fcp-indi.s3.amazonaws.com/"
ROOT = "data/Projects/ADHD200/"
PHENO = ROOT + "RawDataBIDS/"
DERIV = ROOT + "Outputs/fmriprep/fmriprep/"
ATLAS_BASE = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
              "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
              "Parcellations/FreeSurfer5.3/fsaverage5/label/")
ATLAS_FILES = {
    "lh": "463acda4f6c3ae5db4efe1dc03a07d8c95e4c90a",
    "rh": "9ff340896e1766c86d8b7ea680a5a0110654477c",
}
ATLAS_BLOB = "".join(ATLAS_FILES.values())


def fetch(url, limit=10_000_000):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                body = r.read(limit + 1)
            if len(body) > limit:
                raise ValueError("Unexpected public data file size.")
            return body
        except (OSError, urllib.error.URLError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def object_url(key):
    return S3 + urllib.parse.quote(key, safe="/")


def s3_list(prefix, delimiter=""):
    query = {"list-type": "2", "prefix": prefix, "delimiter": delimiter, "max-keys": 1000}
    while True:
        root = ET.fromstring(fetch(S3 + "?" + urllib.parse.urlencode(query)))
        for x in root.findall(".//{*}CommonPrefixes/{*}Prefix"):
            yield (x.text, None, 0)
        for x in root.findall(".//{*}Contents"):
            yield (x.find("{*}Key").text, x.find("{*}ETag").text, int(x.find("{*}Size").text))
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            break
        query["continuation-token"] = token


def read_metadata(n):
    """Join anonymous IDs to binary labels using the published phenotypic CSVs."""
    if n == 226:
        paths = [PHENO + "NYU_phenotypic.csv"]
    else:
        paths = sorted(k for k, etag, size in s3_list(PHENO, "/")
                       if size and k.endswith("_phenotypic.csv"))
    records = {}
    for key in paths:
        csv_rows = csv.DictReader(io.StringIO(fetch(object_url(key)).decode("utf-8-sig")))
        for raw in csv_rows:
            r = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k is not None}
            sid = r.get("scandir id") or r.get("id") or ""
            dx = r.get("dx", "")
            if not re.fullmatch(r"\d{1,7}", sid) or dx not in {"0", "1", "2", "3"}:
                continue
            sid = sid.zfill(7)
            y = int(dx != "0")
            if sid in records and records[sid][0] != y:
                raise ValueError("Conflicting public phenotype labels.")
            records[sid] = (y, r)
    if not records:
        raise ValueError("No valid public ADHD-200 phenotypes.")
    return records


def candidate(sid, record):
    """Choose the first published resting run passing the available QC flag."""
    y, row = record
    entries = []
    for key, etag, size in s3_list(DERIV + "sub-" + sid + "/"):
        if not key.endswith("_bold.dtseries.nii") or "_task-rest_" not in key or not size:
            continue
        if size > 300_000_000:
            continue
        m = re.search(r"_run-(\d+)_bold\.dtseries\.nii$", key)
        run = int(m.group(1)) if m else 1
        qc = row.get("qc_rest_" + str(run), "")
        if qc and qc not in {"1", "1.0"}:
            continue
        entries.append((key, etag, size))
    if not entries:
        return None
    key, etag, size = min(entries)
    return sid, y, key, etag, size


def select(n, update):
    """Public balanced 40 (prefer Nilearn IDs) or all eligible NYU records."""
    from nilearn.datasets.func import adhd_ids
    original = set(adhd_ids())
    records = read_metadata(n)
    existing = {m.group(1) for key, _, _ in s3_list(DERIV, "/")
                if (m := re.search(r"/sub-(\d{7})/$", key))}
    eligible = sorted(set(records).intersection(existing),
                      key=lambda sid: (sid not in original, sid))
    if not eligible:
        raise ValueError("No labeled public derivative directories.")
    if n == 40:
        # Avoid listing hundreds of remote directories unnecessarily.
        selected = []
        counts = [0, 0]
        for sid in eligible:
            y = records[sid][0]
            if counts[y] == 20:
                continue
            item = candidate(sid, records[sid])
            if item:
                selected.append(item)
                counts[y] += 1
            if counts == [20, 20]:
                break
        if counts != [20, 20]:
            raise ValueError("Could not construct the balanced public 40-subject cohort.")
    else:
        with ThreadPoolExecutor(max_workers=8) as pool:
            selected = [r for r in pool.map(lambda sid: candidate(sid, records[sid]), eligible) if r]
        if len(selected) < 40:
            raise ValueError("Too few eligible public NYU records.")
    selected.sort(key=lambda item: item[0])
    return selected, len(set(s[0] for s in selected) & original)


def atlas_lookup(cache):
    """Read pin-verified Schaefer FreeSurfer fsaverage5 annotations."""
    import numpy as np
    from nibabel.freesurfer.io import read_annot
    lookup = {}
    offset = 0
    for h, side in (("lh", "LEFT"), ("rh", "RIGHT")):
        name = h + ".Schaefer2018_100Parcels_7Networks_order.annot"
        path = cache / name
        payload = path.read_bytes() if path.is_file() else fetch(ATLAS_BASE + name)
        blob = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
        if blob != ATLAS_FILES[h]:
            raise ValueError("Schaefer atlas checksum mismatch.")
        if not path.is_file():
            path.write_bytes(payload)
        labels, _, names = read_annot(str(path))
        indices = [i for i, label in enumerate(names) if label.startswith(b"7Networks_")]
        if len(labels) != 10242 or len(indices) != 50:
            raise ValueError("Unexpected fsaverage5 Schaefer atlas labels.")
        a = np.zeros(len(labels), dtype=int)
        for i, k in enumerate(indices):
            a[labels == k] = offset + i + 1
        offset += len(indices)
        lookup["CIFTI_STRUCTURE_CORTEX_" + side] = a
    if set(np.concatenate(list(lookup.values()))) != set(range(101)):
        raise ValueError("Atlas does not have the expected cortical parcel labels.")
    return lookup


def parcel_series(path, lookup):
    import nibabel as nib
    import numpy as np
    from scipy.signal import detrend
    img = nib.load(str(path))
    axis = img.header.get_axis(1)
    data = np.asarray(img.dataobj, dtype=np.float32)
    out = np.empty((data.shape[0], 100), dtype=np.float64)
    seen = set()
    for structure, index, brain in axis.iter_structures():
        if structure not in lookup:
            continue
        lut = lookup[structure]
        if len(lut) != brain.nvertices[structure]:
            raise ValueError(f"Public CIFTI mesh vertex counts: data={brain.nvertices[structure]}, atlas={len(lut)}.")
        labels = lut[brain.vertex]
        cortex = data[:, index]
        for k in np.unique(labels):
            if k:
                out[:, k-1] = np.mean(cortex[:, labels == k], axis=1, dtype=np.float64)
                seen.add(int(k))
    if seen != set(range(1, 101)) or len(out) < 30 or not np.isfinite(out).all():
        raise ValueError("Public CIFTI is incomplete or contains nonfinite parcels.")
    out = detrend(out, axis=0)
    sd = out.std(axis=0)
    if np.any(sd <= 1e-12):
        raise ValueError("Constant cortical parcel.")
    return ((out - out.mean(0)) / sd).astype(np.float32)


def series(item, lookup, cache):
    """Stream one large official object to private temporary storage and cache parcels."""
    import numpy as np
    _, _, key, etag, size = item
    ident = hashlib.sha256((ATLAS_BLOB + key + str(etag)).encode()).hexdigest()
    target = cache / (ident + ".npy")
    if target.is_file():
        x = np.load(target, allow_pickle=False)
        if x.ndim == 2 and x.shape[1] == 100 and len(x) >= 30 and np.isfinite(x).all():
            return x
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                path = Path(tmp) / "bold.dtseries.nii"
                copied = 0
                with urllib.request.urlopen(object_url(key), timeout=90) as r, path.open("wb") as out:
                    while block := r.read(1024 * 1024):
                        copied += len(block)
                        if copied > size:
                            raise OSError("Public object changed during download.")
                        out.write(block)
                if copied != size:
                    raise OSError("Public object download ended early.")
                x = parcel_series(path, lookup)
                candidate_path = Path(tmp) / "parcels.npy"
                np.save(candidate_path, x, allow_pickle=False)
                candidate_path.replace(target)
                return x
        except (OSError, urllib.error.URLError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def public_parcels(n, update):
    """Return standardized local T×100 parcels before any cohort-level fit."""
    import numpy as np
    from .config import DATA
    cache = DATA / "public-cifti-fsaverage5-v2"
    cache.mkdir(parents=True, exist_ok=True)
    update(2, "Reading public ADHD-200 phenotypes and available fMRIPrep runs")
    selected, overlap = select(n, update)
    lookup = atlas_lookup(cache)
    update(3, f"Downloading and extracting public cortical parcels · {len(selected)} eligible subjects")
    blocks = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, x in enumerate(pool.map(lambda item: series(item, lookup, cache), selected)):
            blocks.append(x)
            update(3 + int(11 * (i+1) / len(selected)),
                   f"Public cortical parcel extraction · {i+1} of {len(selected)}")
    combined = np.vstack(blocks)
    parcels_le = np.ascontiguousarray(combined.astype(combined.dtype.newbyteorder("<"), copy=False))
    parcels_hash = hashlib.sha256(json.dumps([parcels_le.dtype.str, parcels_le.shape], separators=(",", ":")).encode() + b"\0" + parcels_le.tobytes()).hexdigest()
    y = np.array([r[1] for r in selected], dtype=int)
    manifest = {
        "source": "ADHD-200 INDI public S3 fMRIPrep CIFTI derivatives",
        "source_url": S3 + DERIV,
        "method": "Schaefer 100 cortical parcel means, linear detrend, per-parcel z-score",
        "atlas_mesh": "fsaverage5 (10242 vertices per hemisphere)",
        "atlas_git_blobs": ATLAS_FILES,
        "selection": ("Balanced 20/20; prefer original Nilearn IDs when available, fill in sorted ID order"
                      if n == 40 else "All labeled NYU training-release records with eligible public CIFTI"),
        "nilearn_id_overlap": overlap,
        "eligible_subjects": len(y),
        "raw_parcels_sha256": parcels_hash,
        "dataset_fingerprint": hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest(),
    }
    return blocks, y, manifest


def public_regions(n, update):
    """Return the legacy global PCA calculation for descriptive lab runs."""
    import numpy as np
    from sklearn.decomposition import PCA
    blocks, y, manifest = public_parcels(n, update)
    update(15, "Projecting 100 standardized cortical parcels into 20 shared principal components")
    z = PCA(n_components=20, svd_solver="full").fit_transform(np.vstack(blocks)).astype(np.float32)
    b = list(np.split(z, np.cumsum(list(map(len, blocks)))[:-1]))
    manifest["method"] += ", group PCA to 20"
    return b, y, manifest
