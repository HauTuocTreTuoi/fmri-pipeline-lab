"""Summarize matched synthetic hardware cases, failing closed on coverage."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

PROTOCOL="fixed-umap-hardware-sweep-v1"
EXPECTED_ANCHOR="ac2582bdb8f9ac82d2b2712a8f0388f0bf667cbad530f2b426cc19d4ea8ac7d4"
FAMILIES=("rho_boundary","ordinary","underflow","near_tied_neighbors","asymmetric")
EXPECTED=("macos-15","ubuntu-24.04","ubuntu-24.04-arm","windows-2025")
PHASES={
    "neighbor_distance_and_order":("distance","neighbor_order"),
    "dynamic_calibration":("calibration_sigma","calibration_rho","calibrated_weights"),
    "frozen_membership_and_union":("native_frozen_weights","native_union"),
}
METRICS=("native_error","strict_error","native_vs_strict")


def q(v,p):
    v=sorted(v)
    return v[min(len(v)-1,int((len(v)-1)*p))]


def family_stats(rows):
    out={"cases":len(rows),"neighbor_order_changed_cases":sum(x["distance_order_changes_vs_exact"]>0 for x in rows)}
    for mode in METRICS:
        values=[x[mode] for x in rows]
        ulps=[k[1] for k in values]
        abses=[k[2] for k in values]
        out[mode]={"cases_different":sum(k[0]>0 for k in values),"weights_different":sum(k[0] for k in values),
                   "case_max_ulp_median":q(ulps,.5),"case_max_ulp_p95":q(ulps,.95),"max_ulp":max(ulps),
                   "case_max_abs_p95":q(abses,.95),"max_abs":max(abses),"zero_transitions":sum(k[3] for k in values)}
    return out


def combine(files):
    r={}
    expected_ids=[f+":"+str(i) for f in FAMILIES for i in range(500)]
    for p in files:
        loaded=json.loads(p.read_text(encoding="utf-8"))
        env=loaded["environment"]
        label=env["label"]
        if label not in EXPECTED or label in r:
            raise RuntimeError("unexpected or duplicate platform label: "+label)
        cases=loaded["cases"]
        if loaded["protocol"]!=PROTOCOL or loaded["input_anchor"]!=EXPECTED_ANCHOR or loaded["case_count"]!=2500 or [x["id"] for x in cases]!=expected_ids:
            raise RuntimeError("fixture protocol or complete ordered case IDs did not match")
        if env["python"]!="3.12.10" or env["numba_threads"]!=1 or env["numba_target"]!="generic":
            raise RuntimeError("lockfile/runtime guard failed")
        r[label]=loaded
    if set(r)!=set(EXPECTED):
        raise RuntimeError("all four platform artifacts are required")
    reference=r[EXPECTED[0]]
    for a in EXPECTED[1:]:
        check=r[a]
        if reference["input_anchor"]!=check["input_anchor"] or reference["environment"]["libraries"]!=check["environment"]["libraries"]:
            raise RuntimeError("input anchors or pinned dependency versions differed")
        for u,v in zip(reference["cases"],check["cases"]):
            if u["input"]!=v["input"]:
                raise RuntimeError("fixture inputs differed")
            for key in ("reference_weights","reference_union"):
                if u["stages"][key]!=v["stages"][key]:
                    raise RuntimeError("explicit reference output differed across platforms: "+key+" "+u["id"])
    pairs={}
    for a,b in combinations(EXPECTED,2):
        stages={f:{k:Counter() for k in PHASES} for f in FAMILIES}
        exact={f:Counter() for f in FAMILIES}
        for u,v in zip(r[a]["cases"],r[b]["cases"]):
            f=u["family"]
            x,y=u["stages"],v["stages"]
            for phase,fields in PHASES.items():
                first=next((key for key in fields if x[key]!=y[key]),"match")
                stages[f][phase][first]+=1
            for key in ("native_frozen_weights","strict_frozen_weights","native_union","strict_union"):
                exact[f][key]+=int(x[key]!=y[key])
        pairs[a+" vs "+b]={"first_difference_within_separate_arms":stages,
                             "differing_fixture_counts_by_stage":exact}
    by_runner={}
    for a in EXPECTED:
        by_runner[a]={"environment":r[a]["environment"],"by_family":{
            f:family_stats([x for x in r[a]["cases"] if x["family"]==f]) for f in FAMILIES}}
    return {"protocol":PROTOCOL,"matched_case_executions":10000,"unique_synthetic_fixtures":2500,
            "cpu_os_configurations":4,"fixture_families":list(FAMILIES),"input_anchor":reference["input_anchor"],
            "reference_weights_and_union_identical_across_all_environments":True,
            "platforms":by_runner,"paired_cross_platform":pairs,
            "interpretation":"This is a CPU/OS and build portability test, not a CPU-only attribution, fMRI result, or paper reproduction. Error versus the explicitly rounded numerical weighting implementation is diagnostic, not a model performance metric."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,required=True)
    p.add_argument("--summary",type=Path,required=True)
    a=p.parse_args()
    out=combine(sorted(a.artifacts.glob("hardware-sweep-*/cases.json")))
    a.summary.parent.mkdir(parents=True,exist_ok=True)
    a.summary.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print("HARDWARE_SWEEP_COMBINED",json.dumps(out,separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
