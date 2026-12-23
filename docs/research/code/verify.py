"""Integrity checks for aggregate evidence. Run with Python 3.12 and NumPy 2.3."""
from pathlib import Path
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1]/"data"

def read(name):
    return json.loads((DATA/name).read_text())

def csvdata(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))

ny = read("nyu.json")
replay = read("replay40.json")
assert (ny["repeats"],ny["participants"],ny["controls"]) == (200,226,103)
metrics = {r["branch"]:r for r in csvdata("study_performance.csv")}
for key,old in [("all","all"),("pde","pde"),("global_selection","selected"),("training_selection",None)]:
    scores=np.asarray(ny[key]["scores"])
    curve=np.asarray(ny[key]["mean_roc"])
    assert scores.shape==(200,3) and curve.shape==(104,2)
    assert np.all((scores[:,1]>=0)&(scores[:,1]<=226))
    assert np.all(np.diff(curve.ravel())>=-1e-9)
    area=np.trapezoid(curve.ravel(),np.repeat(np.arange(104)/103,2))
    assert np.isclose(area,scores[:,2].mean(),atol=1e-9,rtol=0)
    if old:
        assert abs(scores[:,0].mean()-float(metrics[old]["acc"]))<1e-10
        assert abs(area-float(metrics[old]["auc"]))<.00001
    print(f"{key:20s}   accuracy {100*scores[:,0].mean():.2f}%   AUC {area:.6f}   correct {int(scores[:,1].sum())}/45200")

paired=csvdata("study_paired_accuracy.csv")
for key,col in [("training_selection","inside_cv"),("global_selection","before_cv")]:
    np.testing.assert_allclose([float(r[col]) for r in paired],np.array(ny[key]["scores"])[:10,0],atol=1e-12)
for old,new in zip(csvdata("study_pde_repeats.csv"),ny["pde"]["scores"],strict=True):
    assert abs(float(old["acc"])-new[0])<1e-12
assert [v["pde"]["correct"] for v in replay.values()]==[30,20]
assert [v["training_selection"]["correct"] for v in replay.values()]==[26,29]
h=read("umap-hosts.json")
assert len(h["all_pairs"])==6 and all(p["same_input"] and p["same_strict_reference"] for p in h["all_pairs"])
assert sum(p["same_native_embedding"] for p in h["all_pairs"])==1
a,d=[next(host for host in h["hosts"] if host["replica"]==key) for key in "ad"]
for key in ["input_sha256","curve_ab","graph_indices_sha256","graph_indptr_sha256"]:
    assert a["native"][key]==d["native"][key]
for key in ["graph_weights_sha256","embedding_sha256"]:
    assert a["native"][key]!=d["native"][key]
jobs=read("hardware.json")["native_jobs"]
assert len(jobs)==50
assert {k:sum(j["scores"]["pde"]["mean"]==k for j in jobs) for k in [45,50,60]}=={45:16,50:14,60:20}
assert all(j["scores"]["all"]["mean"]==52.5 and j["scores"]["selected"]["mean"]==37.5 for j in jobs)
print("Verified archived results, paired checks, ROC areas, UMAP comparisons and hosted jobs.")

