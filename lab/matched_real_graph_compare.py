"""Read two aggregate runner records; do not turn unmatched provenance into a pass."""
import argparse
import json
from pathlib import Path

ARMS = ("native_graph", "calibration_only", "edge_only", "both")
RUNNERS = ("ubuntu-24.04", "windows-2025")


def flatten(x,p=""):
    return {(p+k):v for k,v in x.items() if not isinstance(v,dict)} | {
        k:v for a,b in x.items() if isinstance(b,dict) for k,v in flatten(b,p+a+".").items()}


def combine(records):
    if len(records) != 2 or {x["runner"] for x in records} != set(RUNNERS):
        raise ValueError("expected one summary per named platform")
    a,b = (next(x for x in records if x["runner"]==host) for host in RUNNERS)
    if (a["protocol"] != "matched-public-40-graph-v1" or a["protocol"] != b["protocol"]
            or a["settings"] != b["settings"] or tuple(a["arms"]) != ARMS or tuple(b["arms"]) != ARMS):
        raise ValueError("run protocol mismatch")
    matching_input = {k:a["provenance"][k]==b["provenance"][k] for k in a["provenance"]}
    fit_input_comparable = all(matching_input[k] for k in ("cohort","count","class_counts","labels",
                                                            "lengths","filtered"))
    report = {"scope":"public reconstructed cohort, no paper replication; CPU and software stack differ",
              "hosts":{r["runner"]:r["environment"]["cpu"] for r in records},
              "provenance_matches":matching_input, "fit_input_comparable":fit_input_comparable, "arms":{}}
    stage_order = ("fit.neighbor_indices","fit.neighbor_distances","fit.rho","fit.sigma",
                   "fit.directed_rows","fit.directed_cols","fit.directed_weights",
                   "graph_indices","graph_indptr","graph_weights","spectral_initialization",
                   "fit.optimizer_init","fit.optimizer_rng","fit.optimizer_edge_schedule","training_embedding",
                   "transform.neighbor_indices","transform.neighbor_distances","transform.rho","transform.sigma",
                   "transform.directed_weights","transform.optimizer_init","transform.optimizer_rng",
                   "embedding","smooth","surface","dx","pde_coefficients","pde_features")
    candidates = []
    for arm in ARMS:
        x,y=a["arms"][arm],b["arms"][arm]
        if x["split"]!=y["split"]:
            raise ValueError("classification folds mismatch")
        dh,dw=flatten(x["stages"]),flatten(y["stages"])
        if set(dh)!=set(dw) or any(k not in dh for k in stage_order):
            raise ValueError("stage summary missing or inconsistent")
        diffs=[k for k in stage_order if dh[k]!=dw[k]]
        graph=all(dh[k]==dw[k] for k in ("graph_indices","graph_indptr","graph_weights",
                   "transform.directed_rows","transform.directed_cols","transform.directed_weights"))
        metrics={r["runner"]:r["arms"][arm]["classifier"] for r in records}
        predictions={k:x["classifier"][k]["prediction_hash"]==y["classifier"][k]["prediction_hash"]
                     for k in ("fivefold","loo")}
        repeated = bool(x["repeat_matches"] and y["repeat_matches"])
        accepted = bool(fit_input_comparable and graph and all(predictions.values()) and repeated)
        if accepted:
            candidates.append(arm)
        report["arms"][arm]={"first_mismatch": diffs[0] if diffs else None,
                             "mismatched_stages":diffs, "graph_match":graph, "prediction_match":predictions,
                             "repeat_match_on_both_hosts":repeated,"candidate_pass":accepted,"metrics":metrics,
                             "legacy_baseline_anchors":{r["runner"]:r["arms"][arm]["legacy_baseline_anchors"]
                                                        for r in records} if arm=="native_graph" else None}
    if not fit_input_comparable:
        report["conclusion"]="not_comparable_due_to_upstream_input_mismatch"
    elif "native_graph" in candidates:
        report["conclusion"]="no_fix_required_for_these_hosts_and_settings"
    elif candidates:
        report["conclusion"]="candidate_only_valid_for_measured_hosts_and_settings"
    else:
        report["conclusion"]="full_fix_not_validated"
    report["minimal_passing_interventions"]=([] if "native_graph" in candidates else
        ([x for x in candidates if x!="both"] or candidates))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_root",type=Path)
    p.add_argument("output",type=Path)
    ar=p.parse_args()
    records=[json.loads(x.read_text(encoding="utf-8")) for x in ar.input_root.glob("*/summary.json")]
    result=combine(records)
    ar.output.parent.mkdir(parents=True,exist_ok=True)
    ar.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("GRAPH_COMBINED",json.dumps(result,separators=(",",":"),allow_nan=False),flush=True)


if __name__=="__main__":
    main()
