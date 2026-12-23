"""Visualize aggregate host a and host d reports from Actions run 51417199702."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import argparse
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("--reports", type=Path, default=Path("actual-ad"), help="Directory containing a/report.json and d/report.json")
ap.add_argument("--output", type=Path, default=Path("actual-ad-plot"))
args=ap.parse_args()
root=args.reports
a,d=[json.loads((root/k/"report.json").read_text()) for k in "ad"]
assert a["native"]["input_sha256"]==d["native"]["input_sha256"]
assert a["strict"]["embedding_sha256"]==d["strict"]["embedding_sha256"]
assert a["density_range"]==d["density_range"]
assert a["native"]["cpu"]!=d["native"]["cpu"]
lo,hi=a["density_range"]
data=[(a["native_raw_density"],"A   AMD EPYC 9V45 — native"),
      (d["native_raw_density"],"B   Intel Xeon 8573C — native"),
      (a["strict_density"],"C   Identical strict reference"),
      (a["native_aligned_density"],"D   AMD — aligned to C"),
      (d["native_aligned_density"],"E   Intel — aligned to C")]
grids=[np.asarray(p["bins"]).T for p,t in data]
delta=np.abs(grids[3]-grids[4])
all_counts=np.stack(grids)
nz=np.argwhere(all_counts.max(0)>0)
ymin,xmin=np.maximum(nz.min(0)-1,0)
ymax,xmax=np.minimum(nz.max(0)+2,all_counts.shape[-1])
step=(hi-lo)/all_counts.shape[-1]
xlim=(lo+xmin*step,lo+xmax*step)
ylim=(lo+ymin*step,lo+ymax*step)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "svg.fonttype":"none"})
fig=plt.figure(figsize=(12,8.3),layout="constrained")
gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,.045])
axes=np.array([[fig.add_subplot(gs[i,j]) for j in range(3)] for i in range(2)])
cb1,cb2=fig.add_subplot(gs[0,3]),fig.add_subplot(gs[1,3])
norm=PowerNorm(gamma=.65,vmin=0,vmax=all_counts.max())
for ax,(p,t),g in zip(axes.flat,data,grids):
 im=ax.imshow(np.ma.masked_equal(g,0),extent=(lo,hi,lo,hi),origin="lower",cmap="Greys",
              norm=norm,interpolation="nearest",aspect="equal")
 ax.set_title(t,fontsize=10.4,fontweight="bold",loc="left",pad=8)
 ax.set(xlim=xlim,ylim=ylim,xlabel="UMAP 1",ylabel="UMAP 2")
 ax.tick_params(labelsize=9)
 ax.text(.02,.02,f"{p['visible_frames']:,} displayed frames",transform=ax.transAxes,
         fontsize=8,ha="left",va="bottom",bbox=dict(facecolor="white",edgecolor="none",alpha=.93))
ax=axes[1,2]
dim=ax.imshow(np.ma.masked_equal(delta,0),extent=(lo,hi,lo,hi),origin="lower",cmap="Greys",
             vmin=0,vmax=int(delta.max()),interpolation="nearest",aspect="equal")
ax.set_title("F   Aligned density difference |D − E|",fontsize=10.4,fontweight="bold",loc="left",pad=8)
ax.set(xlim=xlim,ylim=ylim,xlabel="UMAP 1",ylabel="UMAP 2")
ax.text(.02,.02,f"{np.count_nonzero(delta)} bins differ",transform=ax.transAxes,
        fontsize=8,ha="left",va="bottom",bbox=dict(facecolor="white",edgecolor="none",alpha=.93))
fig.colorbar(im,cax=cb1,label="Frames per bin (A–E, ≥3)")
fig.colorbar(dim,cax=cb2,label="Absolute displayed-count difference (F)")
fig.suptitle("Same real fMRI input, different UMAP representations\n"
            "40 public ADHD-200 participants • 6,683 frames × 20 signals • seed 42 • 31 neighbors",
            fontsize=13,fontweight="bold")
out=args.output
out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/"umap_amd_vs_intel.png",dpi=180,facecolor="white")
fig.savefig(out/"umap_amd_vs_intel.svg",dpi=180,facecolor="white")
print("Displayed density bins:", np.count_nonzero((grids[3]>0)|(grids[4]>0)), "differ:", np.count_nonzero(delta))
print("Frames displayed on aligned panels:",grids[3].sum(),grids[4].sum())
