"""Summarize aggregate-only reducer benchmark files from matched runs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean

ORDER=("umap_native","umap","spectral","diffusion","kernel_pca","isomap","pca")

def compare(paths):
    groups={}
    for path in paths:
        r=json.loads(path.read_text(encoding="utf-8"))
        # Cohort identity, class/row ordering and folds must match before pooling.
        dataset=r["dataset"].get("dataset_fingerprint", r["input_digest"])
        k=(r["source"],r["cohort_option"],r["participants"],dataset,
           r["labels_digest"],r["lengths_digest"],r["split_digest"],
           json.dumps(r["settings"],sort_keys=True),r["solver"])
        groups.setdefault(k,[]).append((path.parent.name,r))
    lines=["# Dimension reduction comparison","",
           "All reported accuracy values are exploratory shared-embedding estimates. "
           "Public and verified archived cohorts are never pooled. Native UMAP is a separate control. "
           "The six candidates use common coordinate scaling; Isomap and kernel PCA use landmarks. "
           "Exact prediction digest equality measures identical decisions, not their fraction of agreement. "
           "AUC is the mean of held-out fold AUCs.",""]
    for k, runs in groups.items():
        source,cohort,n,*_=k
        lines += [f"## {source} cohort option {cohort} — actual n={n}","",
                  f"Matched cohort/folds/settings group: {len(runs)} job(s). "
                  f"Exact filtered-input fingerprints: {len({r['filtered_digest'] for _,r in runs})}. "
                  f"Rounded filtered-input fingerprints (5dp): {len({r['filtered_rounded_digest_5dp'] for _,r in runs})}. "
                  "Multiple exact fingerprints mean end-to-end comparison, not isolation of reduction on byte-identical input.","",
                  "| Job / pass | Method | Accuracy | Balanced acc. | Fold AUC | LOO | Zero pair | Same-host agreement | Status |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        successful={m:[] for m in ORDER}
        for name,r in runs:
            e=r["environment"]
            for p in r["passes"]:
                for method in ORDER:
                    a=p["methods"].get(method,{})
                    job=f"{name} ({e['os']} {e['machine']}) / {p['pass']}"
                    if a.get("status")!="completed":
                        lines.append(f"| {job} | {method} | — | — | — | — | — | — | {a.get('status','missing')} |")
                        continue
                    successful[method].append(a)
                    agree=a.get("same_host_prediction_agreement_pct")
                    ag="—" if agree is None else f"{agree:.2f}%"
                    lines.append(f"| {job} | {method} | {a['accuracy_pct']:.2f}% | {a['balanced_accuracy_pct']:.2f}% | {a['mean_fold_auc']:.3f} | {a['loo_pct']:.2f}% | {a['zero_pde_pair_pct']:.2f}% | {ag} | completed |")
        expected=sum(len(r["passes"]) for _,r in runs)
        lines += ["","| Candidate | Valid / expected passes | Mean acc. | Acc. range | Mean balanced acc. | Mean fold AUC | Unique prediction digests | Unique embedding digests exact / 5dp | Unique PDE digests exact / 6dp |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method,values in successful.items():
            if not values: continue
            acc=[a["accuracy_pct"] for a in values]
            unique=lambda key: len({a[key] for a in values})
            lines.append(f"| {method} | {len(values)}/{expected} | {mean(acc):.2f}% | {min(acc):.2f}–{max(acc):.2f}% | {mean(a['balanced_accuracy_pct'] for a in values):.2f}% | {mean(a['mean_fold_auc'] for a in values):.3f} | {unique('prediction_digest')} | {unique('embedding_digest')} / {unique('embedding_rounded_digest_5dp')} | {unique('pde_digest')} / {unique('pde_rounded_digest_6dp')} |")
        base=[r.get("connectivity_baseline",{}).get("accuracy_pct") for _,r in runs]
        base=[v for v in base if v is not None]
        if base: lines += ["",f"All-210-correlation baseline: {min(base):.2f}–{max(base):.2f}%."]
        lines += ["","Ranking is descriptive, not an independent test of model selection. "
                  "Do not select a method solely from these same-cohort scores.",""]
    if not groups:
        lines.append("No completed or partial aggregate summary was available. No accuracy can be reported.")
    return "\n".join(lines)+"\n"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(compare(sorted(a.directory.rglob("reduction-summary.json"))),encoding="utf-8")

if __name__=="__main__":
    main()
