"""ADHD-200 held-out site inventory: only official phenotype CSVs and object listings."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
from threading import Lock
from urllib import parse, request

from lab import public_data

DEV = "3d33d692a11d425716cc3dfd7e921d687bc004f2357fc6eae8faccb96c2df69d"
HOLD = "b834432b6fd72a47385a63ef792d588a7bcac95e07b1cbf122effa32a4607c28"
SITES = ("Brown", "KKI", "NYU", "NeuroIMAGE", "OHSU", "Peking", "Pittsburgh", "WashU")
SOURCE_RULES = {
    "Brown": r"(brown|bradley|bradleybrown)",
    "KKI": r"(kki|kennedykrieger|kennedykriegerinstitute)",
    "NYU": r"(nyu|newyorkuniversity)",
    "NeuroIMAGE": r"neuroimage",
    "OHSU": r"(ohsu|oregonhealthandscienceuniversity)",
    "Peking": r"(peking|pekinguniversity)",
    "Pittsburgh": r"(pittsburgh|upitt|pitt)",
    "WashU": r"(washu|washingtonuniversity|wustl)",
}
STATUSES = (
    "no_eligible_listed_object", "ambiguous_run_mapping", "qc_missing_or_unrecognized",
    "qc_fail_only", "explicit_qc_pass",
)
QC_PASS = {"1", "1.0"}
QC_FAIL = {"0", "0.0"}
SUBJECT_PREFIX = re.compile(re.escape(public_data.DERIV) + r"sub-(\d{7})/")
PHENO_PATH = re.compile(re.escape("/" + public_data.PHENO) + r"[a-zA-Z0-9_-]+_phenotypic\.csv")
MAX_BYTES = 4_194_304
MAX_REQUESTS = 1200
MIN_PER_CLASS = 81


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def allowed_url(url):
    u = parse.urlsplit(url)
    if (u.scheme, u.netloc, u.fragment) != ("https", "fcp-indi.s3.amazonaws.com", ""):
        return False
    if u.path != "/":
        return not u.query and PHENO_PATH.fullmatch(u.path) is not None
    try:
        p = parse.parse_qs(u.query, keep_blank_values=True, strict_parsing=True)
    except ValueError:
        return False
    if not p.keys() <= {"list-type", "prefix", "delimiter", "max-keys", "continuation-token"}:
        return False
    if p.get("list-type") != ["2"] or p.get("max-keys") != ["1000"]:
        return False
    if len(p.get("prefix", [])) != 1:
        return False
    prefix = p["prefix"][0]
    if prefix in (public_data.PHENO, public_data.DERIV):
        return p.get("delimiter") == ["/"]
    return SUBJECT_PREFIX.fullmatch(prefix) is not None and p.get("delimiter") == [""]


def bounded_fetch():
    lock = Lock()
    opener = request.build_opener(NoRedirect())
    call_count = 0

    @lru_cache(maxsize=1200)
    def fetch(url, limit=MAX_BYTES):
        if not allowed_url(url):
            raise RuntimeError("Request outside the metadata-only allowlist")
        nonlocal call_count
        with lock:
            call_count += 1
            if call_count > MAX_REQUESTS:
                raise RuntimeError("Metadata request budget exhausted")
        try:
            with opener.open(request.Request(url, method="GET"), timeout=25) as response:
                body = response.read(min(limit, MAX_BYTES) + 1)
        except Exception:
            raise RuntimeError("Public metadata request failed; no fallback attempted") from None
        if len(body) > min(limit, MAX_BYTES):
            raise RuntimeError("Metadata response exceeded byte cap")
        return body

    return fetch, lambda: call_count


def file_site(key):
    stem = key.rsplit("/", 1)[-1].removesuffix("_phenotypic.csv").lower()
    stem = re.sub("[^a-z0-9]", "", stem)
    for site, rule in SOURCE_RULES.items():
        if re.fullmatch(rule + r"(?:(?:part)?[1-9]\d*)?", stem):
            return site
    return "Unmapped"


def valid_subject(row):
    sid = row.get("scandir id") or row.get("id") or ""
    dx = row.get("dx", "")
    if not re.fullmatch(r"\d{1,7}", sid) or dx not in {"0", "1", "2", "3"}:
        return None
    return (sid.zfill(7), "control" if dx == "0" else "adhd")


def catalog(metadata_files):
    participants = {}
    unknown_file_count = 0
    for key in sorted(metadata_files):
        site = file_site(key)
        unknown_file_count += site == "Unmapped"
        raw_rows = csv.DictReader(io.StringIO(public_data.fetch(public_data.object_url(key)).decode("utf-8-sig")))
        for raw in raw_rows:
            row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k is not None}
            ident = valid_subject(row)
            if ident is None:
                continue
            sid, label = ident
            qc = tuple(sorted((name, value) for name, value in row.items() if re.fullmatch(r"qc_rest_\d+", name) and value))
            record = (site, label, qc)
            if sid in participants and participants[sid] != record:
                raise RuntimeError("Conflicting site, diagnosis or run QC for one public identity")
            participants[sid] = record
    return participants, unknown_file_count


def resting_files(entries):
    for key, _etag, size in entries:
        if 0 < size <= 300_000_000 and key.endswith("_bold.dtseries.nii") and "_task-rest_" in key:
            yield key


def run_identity(key):
    # BIDS may put additional entities such as space and den after run.
    name = key.rsplit("/", 1)[-1]
    tokens = name.split("_")
    runs = [t[4:] for t in tokens if t.startswith("run-")]
    sessions = [t[4:] for t in tokens if t.startswith("ses-")]
    if (len(runs) > 1 or len(sessions) > 1
            or (runs and not re.fullmatch(r"0*[1-9]\d*", runs[0]))
            or (sessions and not re.fullmatch(r"[A-Za-z0-9]+", sessions[0]))):
        return None
    return (sessions[0] if sessions else "", int(runs[0]) if runs else None)


def inspect_quality(keys, qc):
    """A directory without content or a QC-unverifiable run never counts as strict pass."""
    keys = list(keys)
    if not keys:
        return ("no_eligible_listed_object", False)
    mapped = [run_identity(k) for k in keys]
    # Source QC is indexed by run, not session. Do not infer mapping across sessions.
    if (None in mapped or len({m[0] for m in mapped}) > 1
            or (None in {m[1] for m in mapped} and len({m[1] for m in mapped}) > 1)):
        return ("ambiguous_run_mapping", False)
    value = []
    disagreement = False
    for key, (_session, run) in zip(keys, mapped):
        legacy_num = re.search(r"_run-(\d+)_bold\.dtseries\.nii$", key)
        legacy = int(legacy_num.group(1)) if legacy_num else 1
        actual = run or 1
        disagreement |= legacy != actual
        value.append(qc.get(f"qc_rest_{actual}", ""))
    if any(mark in QC_PASS for mark in value):
        return ("explicit_qc_pass", disagreement)
    if all(mark in QC_FAIL for mark in value):
        return ("qc_fail_only", disagreement)
    return ("qc_missing_or_unrecognized", disagreement)


def digest(sequence):
    return hashlib.sha256(json.dumps(sequence, separators=(",", ":")).encode()).hexdigest()


def verify_previous():
    # Call only selection, never imports or invokes the parcel/image/model code paths.
    development, original_overlap = public_data.select(40, lambda *_: None)
    nyu, _ = public_data.select(226, lambda *_: None)
    dev_ids = {row[0] for row in development}
    nyu_ids = {row[0] for row in nyu}
    held = [row for row in nyu if row[0] not in dev_ids]
    held_ids = {row[0] for row in held}
    checks = {
        "development": len(development), "nilearn_reference_overlap": original_overlap,
        "nyu_pool": len(nyu), "nyu_development_overlap": len(nyu_ids & dev_ids),
        "nyu_holdout": len(held), "overlap_in_frozen_holdout": len(dev_ids & held_ids),
        "development_fingerprint_matches": digest(development) == DEV,
        "holdout_fingerprint_matches": digest(held) == HOLD,
    }
    verified = (
        (len(dev_ids), len(nyu_ids), len(held_ids), len(held)) == (40, 187, 159, 159)
        and checks["nyu_development_overlap"] == 28 and not checks["overlap_in_frozen_holdout"]
        and checks["development_fingerprint_matches"] and checks["holdout_fingerprint_matches"]
    )
    return (verified, development, nyu, checks)


def run_inventory():
    fetch, total_requests = bounded_fetch()
    public_data.fetch = fetch
    verified, development, nyu, checks = verify_previous()
    report = {
        "status": "manifest_gate_failed",
        "frozen_run": 50983710203,
        "historical_inventory": checks,
        "counts_represent": "listed resting CIFTI and published metadata only; not image-level validation",
        "new_site_certified": False,
        "no_scans_or_models": True,
    }
    if not verified:
        report["requests"] = total_requests()
        return report
    dev_ids = {r[0] for r in development}
    prior_ids = dev_ids | {r[0] for r in nyu}
    metadata_paths = [k for k, _etag, size in public_data.s3_list(public_data.PHENO, "/")
                      if size and k.endswith("_phenotypic.csv")]
    participants, unknown_files = catalog(metadata_paths)
    historical_sites = {participants[sid][0] for sid in prior_ids if sid in participants}
    complete = all(sid in participants and participants[sid][0] != "Unmapped" for sid in prior_ids)
    report.update({
        "status": "metadata_inventory_only" if complete else "metadata_inventory_incomplete_prior_crosswalk",
        "historical_sites_verified_from_frozen_40_and_nyu": sorted(historical_sites - {"Unmapped"}),
        "prior_crosswalk_complete": complete,
        "unmapped_phenotype_files": unknown_files,
        "coverage": "site membership checked only against pinned 40 and 187-person NYU pool; other project uses require sign-off",
    })
    listed_subjects = {m.group(1) for k, _etag, _size in public_data.s3_list(public_data.DERIV, "/")
                       if (m := SUBJECT_PREFIX.fullmatch(k))}
    registry = defaultdict(lambda: defaultdict(lambda: {
        **{status: 0 for status in STATUSES}, "labeled": 0,
        "in_prior_40": 0, "in_prior_40_or_nyu_pool": 0, "run_number_changed_vs_legacy": 0,
    }))

    def inspect_one(item):
        sid, (site, label, qc) = item
        if sid in listed_subjects:
            keys = resting_files(public_data.s3_list(public_data.DERIV + "sub-" + sid + "/"))
            status, changed = inspect_quality(keys, dict(qc))
        else:
            status, changed = "no_eligible_listed_object", False
        return site, label, sid in dev_ids, sid in prior_ids, status, changed

    with ThreadPoolExecutor(max_workers=8) as pool:
        for site, label, in_dev, in_prior, status, changed in pool.map(inspect_one, sorted(participants.items())):
            tally = registry[site][label]
            tally["labeled"] += 1
            tally["in_prior_40"] += in_dev
            tally["in_prior_40_or_nyu_pool"] += in_prior
            tally["run_number_changed_vs_legacy"] += changed
            tally[status] += 1

    for site in SITES:
        for label in ("control", "adhd"):
            registry[site][label]
    report["sites"] = {
        site: {
            "class_counts": dict(byclass),
            "seen_in_verified_prior_cohorts": site in historical_sites,
            "meets_planning_count_81_each": all(byclass[label]["explicit_qc_pass"] >= MIN_PER_CLASS
                                               for label in ("control", "adhd")),
            "not_seen_in_verified_cohorts_only": complete and site not in historical_sites and site != "Unmapped",
        }
        for site, byclass in sorted(registry.items())
    }
    report["requests"] = total_requests()
    return report


def self_test():
    def listed(prefix, delimiter):
        return public_data.S3 + "?" + parse.urlencode(
            {"list-type": 2, "prefix": prefix, "delimiter": delimiter, "max-keys": 1000}
        )
    assert allowed_url(listed(public_data.DERIV, "/"))
    assert allowed_url(listed(public_data.DERIV + "sub-1234567/", ""))
    assert allowed_url(public_data.object_url(public_data.PHENO + "NYU_phenotypic.csv"))
    assert not allowed_url(public_data.object_url(public_data.DERIV + "sub-1234567/a.nii"))
    assert not allowed_url(public_data.object_url(public_data.PHENO + "NYU.tsv"))
    assert not allowed_url(listed(public_data.DERIV + "sub-1234567/a.nii", ""))
    assert not allowed_url(listed(public_data.DERIV, "").replace("amazonaws.com", "example.com"))
    assert file_site(public_data.PHENO + "Peking_2_phenotypic.csv") == "Peking"
    assert file_site(public_data.PHENO + "NeuroIMAGE_phenotypic.csv") == "NeuroIMAGE"
    assert file_site(public_data.PHENO + "WashU_phenotypic.csv") == "WashU"
    filename = "sub-1234567_task-rest_run-02_space-fsaverage5_bold.dtseries.nii"
    assert inspect_quality([filename], {"qc_rest_1": "0", "qc_rest_2": "1"}) == ("explicit_qc_pass", True)
    assert inspect_quality([filename], {"qc_rest_2": "0"}) == ("qc_fail_only", True)
    assert inspect_quality([filename], {"qc_rest_1": "1"}) == ("qc_missing_or_unrecognized", True)
    assert inspect_quality([], {"qc_rest_1": "1"}) == ("no_eligible_listed_object", False)
    assert inspect_quality([filename, filename.replace("run-02", "ses-two_run-02")], {}) == ("ambiguous_run_mapping", False)
    assert inspect_quality([filename.replace("run-02", "run-no")], {}) == ("ambiguous_run_mapping", False)
    assert inspect_quality([filename.replace("_run-02", "")], {"qc_rest_1": "1"}) == ("explicit_qc_pass", False)
    print("SITE_FEASIBILITY_SAMPLE_TESTS_PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("site-feasibility/aggregate.json"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        report = run_inventory()
    except Exception:
        # Never emit exceptions with historical subject IDs/prefixes or remote URLs.
        raise SystemExit("Metadata audit halted without releasing row-level data. Check access, provenance, and schema.") from None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("SITE_FEASIBILITY_AGGREGATE", json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
