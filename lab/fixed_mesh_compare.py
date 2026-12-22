"""Compare only aggregate digests; no subject arrays are read."""
import json
from pathlib import Path
import sys

HOSTS={"ubuntu-24.04","windows-2025"}
ARMS=("native","ordered_eval","fixed_coeff","both")
DERIVATIVES=("d0_1","d0_2","d1_1")
BASELINE={"fivefold":"48fb3c3fccc9a3fc7c2f4e0376aae01742e34bb4cd576c77995af19a097c8baa",
          "loo":"fb2254782c63c46d4545acb994a31e81d99a26bbd10999c543a5039b57026809"}


def compare(a,b,source):
    same={k:a["fixed_input"][k]==b["fixed_input"][k] for k in a["fixed_input"]}
    if a["fixed_input"].keys()!=b["fixed_input"].keys() or not all(same.values()):
        return {"comparable":False,"fixed_input_match":same}
    cases={}
    for arm in ARMS:
        l,r=a["arms"][arm],b["arms"][arm]
        m={k:l["stages"][k]==r["stages"][k] for k in l["stages"]}
        assert l["stages"].keys()==r["stages"].keys()
        st={k:m[k] for k in m if k.endswith(".stencil")}
        full={k:m[k] for k in m if k.endswith(".full")}
        inside={k:m[k] for k in m if k.endswith(".interior")}
        downstream={k:m[k] for k in m if k not in {*st,*full,*inside}}
        assert len(st)==len(full)==len(inside)==3
        row={"stencils_match":st,"full_derivatives_match":full,"solver_interior_matches":inside,
             "downstream_match":downstream,"repeat_match_on_both":all((l["repeat_match"],r["repeat_match"])),
             "support_changes_vs_own_native":[x["support_changes_vs_native"] for x in (l,r)],
             "max_abs_coefficient_delta_vs_own_native":[x["max_abs_coefficient_delta_vs_native"] for x in (l,r)]}
        if not row["repeat_match_on_both"]:
            raise RuntimeError("same-host solver replay failed to repeat")
        if source=="real":
            row["classifier"]={}
            for name in ("fivefold","loo"):
                x,z=l["classifier"][name],r["classifier"][name]
                row["classifier"][name]={"primarily_diagnostic_literal_score_counts":[x["correct"],z["correct"]],
                    "predictions_match":x["prediction_hash"]==z["prediction_hash"],
                    "gamma_match":x["gamma_hash"]==z["gamma_hash"],
                    "margins_match":x["margin_hash"]==z["margin_hash"],
                    "min_abs_margins":[x["min_abs_margin"],z["min_abs_margin"]],
                    "near_zero_margins_lt_1e_6":[x["near_zero_margin_count"],z["near_zero_margin_count"]],
                    "matches_previous_9v74_prediction_digest":[q["prediction_hash"]==BASELINE[name] for q in (x,z)]}
        cases[arm]=row
    return {"comparable":True,"fixed_input_match":same,"arms":cases}


def main():
    root,output=map(Path,sys.argv[1:])
    records=[json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/summary.json"))]
    if len(records)!=2 or {r["runner"] for r in records}!=HOSTS:
        raise ValueError("exactly one Windows and one Ubuntu host are required")
    records=sorted(records,key=lambda r:r["runner"])
    if records[0]["settings"]!=records[1]["settings"] or {r["protocol"] for r in records}!={"public-40-frozen-mesh-stencil-v1"}:
        raise ValueError("frozen settings/protocol mismatch")
    out={"host_order":[r["runner"] for r in records],"environments":[r["environment"] for r in records]}
    for source in ("synthetic","real"):
        if not all(source in r for r in records):
            raise ValueError("missing synthetic or real evidence")
        out[source]=compare(*(r[source] for r in records),source)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,allow_nan=False),encoding="utf-8")
    short={k:v for k,v in out.items() if k!="environments"}
    print("FIXED_MESH_COMBINED",json.dumps(short,separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
