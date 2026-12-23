"""Score two distinct tables from the same original 40 participants on one fixed partition."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
from replay_nyu import select, np, StratifiedKFold, SVC, roc_auc_score

HASHES = {
    "paper_40.npz":"2ad4c66da269efaaf5f08548e4555e94061bddf88c3778db75eb973ad15c4612",
    "features_40.npz":"36df211d1eb5c71a6bb7f66665ba840d27dbef5ae2ad439dc9a101c5e768659c",
}


def score(source, name):
    raw = source.read("fMRI_Pipeline_Lab/data/"+name)
    if hashlib.sha256(raw).hexdigest()!=HASHES[name]:
        raise ValueError("Expected the matching original cohort features")
    with np.load(io.BytesIO(raw),allow_pickle=False) as d:
        y, x = d["y"].astype(int), d["cbc"]
        pair = d["pde"][:, [2,4]]  # column order differs from NYU
    old = select(x,y)
    splits = list(StratifiedKFold(5).split(x,y))
    result = {}
    for method in ["all","pde","training_selection","global_selection"]:
        estimates = np.empty_like(y)
        prob = np.zeros(len(y))
        sizes = []
        for tr,te in splits:
            f = x
            if method=="pde":
                f = pair
            if method=="global_selection":
                f = x[:,old]
            if method=="training_selection":
                f = x[:,select(x[tr],y[tr])]
            sizes.append(f.shape[1])
            clf = SVC(C=2.5,kernel="rbf",probability=True,random_state=0).fit(f[tr],y[tr])
            estimates[te] = clf.predict(f[te])
            prob[te] = clf.predict_proba(f[te])[:,1]
        result[method] = dict(correct=int((estimates==y).sum()),accuracy=float((estimates==y).mean()),
                              auc=float(roc_auc_score(y,prob)),columns_per_fold=sizes)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as source:
        print(json.dumps({n:score(source,n) for n in HASHES},indent=2))

