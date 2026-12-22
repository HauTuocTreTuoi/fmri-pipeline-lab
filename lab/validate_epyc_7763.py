"""Gate the bounded EPYC 7763 replay and summarize only qualified comparisons."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import re

from .matched_real_graph_compare import flatten

LANES = ("linux-a", "linux-b", "linux-c", "linux-reference", "windows-reference")
ARMS = ("native_graph", "edge_only")
MATCH_KEYS = ("cohort", "count", "class_counts", "labels", "lengths", "filtered")
GRAPH_KEYS = ("graph_indices","graph_indptr","graph_weights",
              "transform.directed_rows","transform.directed_cols","transform.directed_weights")


def is_7763(cpu):
    return bool(re.search(r"\bAMD\s+EPYC\s+7763\b", cpu, re.I))


def gate(output):
    lane, cpu = os.environ["AUDIT_RUNNER"], os.environ["AUDIT_CPU"].strip()
    if lane not in LANES or not cpu:
        raise RuntimeError("missing or invalid platform identity")
    qualified = is_7763(cpu)
    run = qualified or lane.endswith("-reference")
    status = {"lane":lane,"cpu":cpu,"qualified":qualified,"selected":run,"os":os.environ["RUNNER_OS"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(status),encoding="utf-8")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a",encoding="utf-8") as f:
        f.write("run="+("true" if run else "false")+"\n")
    print("EPYC_GATE",json.dumps(status),flush=True)


def compare_arms(x,y,arm,matched):
    a,b=x["arms"][arm],y["arms"][arm]
    if a["split"]!=b["split"]:
        raise RuntimeError("classification split mismatch")
    dh,dw=flatten(a["stages"]),flatten(b["stages"])
    if set(dh)!=set(dw) or not set(GRAPH_KEYS)<=dh.keys():
        raise RuntimeError("incomplete replay stage summaries")
    pr={k:a["classifier"][k]["prediction_hash"]==b["classifier"][k]["prediction_hash"]
        for k in ("fivefold","loo")}
    graph_match=all(dh[k]==dw[k] for k in GRAPH_KEYS)
    repeats=bool(a["repeat_matches"] and b["repeat_matches"])
    return {"matched_graph":graph_match,"matched_predictions":pr,
            "repeat_match_on_both_hosts":repeats,
            "candidate_pass":bool(matched and graph_match and repeats and all(pr.values())),
            "differing_stage_hashes":[k for k in dh if dh[k]!=dw[k]],
            "differing_solver_hashes":[k for k in a["solver"] if a["solver"][k]!=b["solver"][k]]}


def combine(gates,replays):
    if set(gates)!=set(LANES):
        raise RuntimeError("not all five CPU allocations were observed")
    for lane,g in gates.items():
        if (g["lane"]!=lane or g["qualified"]!=is_7763(g["cpu"])
                or g["selected"]!=(g["qualified"] or lane.endswith("-reference"))):
            raise RuntimeError("hardware audit provenance mismatch")
    if set(replays)!={k for k,v in gates.items() if v["selected"]}:
        raise RuntimeError("expected complete reports for both references and all qualified lanes")
    for k,r in replays.items():
        if (r["runner"]!=k or r["environment"]["cpu"].strip()!=gates[k]["cpu"]
                or r["protocol"]!="matched-public-40-graph-v1" or tuple(r["arms"])!=ARMS):
            raise RuntimeError("replay does not match recorded hardware")
    qualified=[k for k,v in gates.items() if v["qualified"]]
    output={"scope":"no CPU-only inference, no accuracy tuning or paper reproduction",
            "allocations":gates,"qualified_7763":qualified,"comparisons":[],"qualified_replay_metrics":{}}
    for k in qualified:
        output["qualified_replay_metrics"][k]={
            a:{scheme:{f:v for f,v in m.items() if f not in ("gamma_hash","prediction_hash")}
               for scheme,m in replays[k]["arms"][a]["classifier"].items()} for a in ARMS}
    for k,j in combinations(tuple(replays),2):
        if not ({k,j}&set(qualified)):
            continue  # Do not count reference-only measurements as EPYC 7763 evidence.
        a,b=replays[k],replays[j]
        match={v:a["provenance"][v]==b["provenance"][v] for v in a["provenance"]}
        matched=all(match[v] for v in MATCH_KEYS)
        if a["settings"]!=b["settings"]:
            raise RuntimeError("cross-host settings differ")
        results={arm:compare_arms(a,b,arm,matched) for arm in ARMS}
        output["comparisons"].append({"lanes":[k,j],"systems":[gates[k]["os"],gates[j]["os"]],
                                       "matched_inputs":matched,"provenance_matches":match,
                                       "arms":results,"edge_restores_native_drift":bool(
                                           results["edge_only"]["candidate_pass"] and
                                           results["native_graph"]["repeat_match_on_both_hosts"] and
                                           not results["native_graph"]["candidate_pass"])})
    pairs=output["comparisons"]
    matched_pairs=[x for x in pairs if x["matched_inputs"]]
    if not qualified:
        output["conclusion"]="no_qualified_7763_cpu_allocated"
    elif not matched_pairs:
        output["conclusion"]="qualified_cpu_found_but_no_exact_matched_input_pair"
    elif not any(x["arms"]["edge_only"]["candidate_pass"] for x in matched_pairs):
        output["conclusion"]="edge_rounding_not_validated_for_qualified_pair"
    elif any(x["edge_restores_native_drift"] for x in matched_pairs):
        output["conclusion"]="edge_rounding_restored_repeatability_on_at_least_one_qualified_pair"
    else:
        output["conclusion"]="edge_rounding_matched_at_least_one_qualified_pair_but_native_drift_not_reproduced"
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("gate","compare"))
    p.add_argument("path",type=Path)
    a=p.parse_args()
    if a.kind=="gate":
        return gate(a.path)
    statuses,reports={},{}
    for folder in a.path.glob("epyc-*"):
        g=json.loads((folder/"status.json").read_text(encoding="utf-8"))
        if g["lane"] in statuses:
            raise RuntimeError("duplicate lane")
        statuses[g["lane"]]=g
        report=folder/"summary.json"
        if report.is_file():
            reports[g["lane"]]=json.loads(report.read_text(encoding="utf-8"))
    print("EPYC_COMBINED",json.dumps(combine(statuses,reports),separators=(",",":"),allow_nan=False),flush=True)


if __name__=="__main__":
    main()
