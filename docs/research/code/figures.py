"""Build all monochrome figures from published aggregates. No scans or network needed."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"figures"
OUT.mkdir(exist_ok=True)
def read(name):
    return json.loads((ROOT/"data"/(name+".json")).read_text())

archive, hw = read("archive"), read("hardware")
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":12.5,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "axes.edgecolor":"0.3",
                     "axes.titlelocation":"left","axes.titlesize":14,
                     "axes.titleweight":"bold", "axes.labelsize":12.5,
                     "xtick.labelsize":11.5, "ytick.labelsize":12,
                     "xtick.major.size":3, "ytick.major.size":0,
                     "axes.axisbelow":True, "axes.labelpad":7,
                     "text.color":"0.09","axes.labelcolor":"0.13",
                     "xtick.color":"0.18", "ytick.color":"0.12",
                     "axes.unicode_minus":True, "savefig.dpi":175})
def save(f, name):
    f.savefig(OUT/(name+".png"), bbox_inches="tight", pad_inches=.16,facecolor="white")
    plt.close(f)

def axis(a, low, high, step, label):
    a.set_xlim(low,high)
    a.set_xticks(np.arange(low,high+.00001,step))
    a.set_xlabel(label)
    a.grid(axis="x",color=".88",lw=.85)
    a.tick_params(axis="y",pad=11)

def restarts():
    f,a=plt.subplots(figsize=(8.7,3.35))
    labels=["Saved coefficients","Saved UMAP map","Original signals, new map","Refit signals on Windows","Refit signals on Colab"]
    values=[100*archive["accuracy"][name+"-40"]["pde"]["five"] for name in
            ("supplied","paper_fixed","paper_bold","paired_local","xeon_default")]
    axis(a,0,100,20,"Five-fold accuracy (%)   ·   original 40 participants")
    a.set(yticks=list(range(5)),yticklabels=labels,ylim=(4.57,-.55))
    a.axvline(50, color=".45",lw=1.1,ls=(0,(4,4)))
    for i,v in enumerate(values):
        a.hlines(i,0,v,lw=1.5,color=".48")
        a.plot(v,i,"o",mfc="white" if i<2 else "k",mec="k",ms=8,mew=1.4)
        a.text(v+2.8,i,f"{v:g}%  ({round(v*.4)}/40)",va="center",fontsize=12.2, bbox=dict(fc="white",ec="none",pad=.5))
    a.axhline(2.5,color=".75",lw=.8)
    save(f,"restart")

def umap(reports):
    # These optional public Actions reports are never committed as raw grids.
    grids={}
    for replica in ("a","d"):
        report=json.loads((reports/replica/"report.json").read_text())
        known=next(h for h in read("umap-hosts")["hosts"] if h["replica"]==replica)
        for key in ("protocol","replica","density_range","dataset_fingerprint","strict","native"):
            if report[key] != known[key]:
                raise ValueError("Expected the original public host reports from run 51417199702")
        for suffix,name in (("_raw","native_raw_density"),("_aligned","native_aligned_density")):
            grids[replica+suffix]=np.asarray(report[name]["bins"]).T
        common=np.asarray(report["strict_density"]["bins"]).T
        if replica=="d":
            assert np.array_equal(grids["strict"],common)
        grids["strict"]=common
    hosts=read("umap-hosts")["hosts"]
    a,d=[next(h for h in hosts if h["replica"]==name) for name in ("a","d")]
    assert a["native"]["input_sha256"]==d["native"]["input_sha256"]
    assert len(set(h["strict"]["embedding_sha256"] for h in hosts))==1
    assert all(np.all((g==0)|(g>=3)) for g in grids.values())
    lo,hi=a["density_range"]
    grids["difference"]=np.abs(grids["a_aligned"]-grids["d_aligned"])
    assert np.count_nonzero(grids["difference"])==306
    assert np.count_nonzero(grids["a_aligned"]+grids["d_aligned"])==336
    # All subplots retain a square coordinate unit and identical bounds.
    fig=plt.figure(figsize=(12.3,9.85))
    axes = [fig.add_axes([.055+.327*j,.615-.424*i,.251,.319]) for i in range(2) for j in range(3)]
    names=["a_raw","d_raw","strict","a_aligned","d_aligned","difference"]
    labels=["A   AMD EPYC 9V45","B   Intel Xeon 8573C","C   Shared reference",
            "D   AMD aligned to C","E   Intel aligned to C","F   Difference |D − E|"]
    for j,(ax,k,title) in enumerate(zip(axes,names,labels)):
        diff=k=="difference"
        count=grids[k]
        im=ax.imshow(np.ma.masked_equal(count,0),origin="lower",aspect="equal",
                     cmap=ListedColormap(plt.cm.Greys(np.linspace(.20,1,256))),
                     extent=(lo,hi,lo,hi),interpolation="nearest",vmin=0 if diff else 3,
                     vmax=14 if diff else 50)
        ax.set(xlim=(-6.5,6.5),ylim=(-6.5,6.5),xticks=[-6,-3,0,3,6],yticks=[-6,-3,0,3,6],
               xlabel="UMAP coordinate 1",ylabel="UMAP coordinate 2" if j%3==0 else None)
        ax.spines["left"].set_visible(True)
        ax.tick_params(axis="y",length=3)
        ax.set_title(title,pad=8)
        if j in (0,5):
            bar=fig.add_axes([.07,.082,.535,.021] if not diff else [.712,.082,.242,.021])
            c=fig.colorbar(im,cax=bar,orientation="horizontal",ticks=[3,10,20,30,40,50] if not diff else [0,5,10,14])
            c.set_label("A–E    Displayed frames per bin" if not diff else "F    Absolute count difference",fontsize=12.4)
    save(fig,"umap")
    f,axes=plt.subplots(1,3,figsize=(11.7,4.35))
    f.subplots_adjust(left=.058,right=.992,bottom=.23,top=.86,wspace=.17)
    for j,(ax,key,title) in enumerate(zip(axes, names[3:], ["AMD EPYC 9V45","Intel Xeon 8573C","Absolute difference"])):
        diff=j==2
        im=ax.imshow(np.ma.masked_equal(grids[key],0),origin="lower",aspect="equal",
                     cmap=ListedColormap(plt.cm.Greys(np.linspace(.20,1,256))),
                     extent=(lo,hi,lo,hi),interpolation="nearest",vmin=0 if diff else 3,vmax=14 if diff else 50)
        ax.set(xlim=(-4.8,5.7),ylim=(-6.1,6.35),xticks=[-4,-2,0,2,4],yticks=[-6,-3,0,3,6],
               xlabel="UMAP 1",ylabel="UMAP 2" if j==0 else None)
        ax.spines["left"].set_visible(True)
        ax.set_title(title,loc="center",pad=8)
        if j in [1,2]:
            c=f.colorbar(im,cax=f.add_axes([.126,.024,.464,.035] if j==1 else [.718,.024,.237,.035]),
                         orientation="horizontal",ticks=[3,10,20,30,40,50] if j==1 else [0,5,10,14])
            c.set_label("Displayed frames per bin" if j==1 else "Difference in frames per bin",fontsize=12)
    save(f,"aligned")

def variability():
    f,a=plt.subplots(figsize=(8.6,2.95))
    x=[np.array(archive["split_accuracy"][k])*100 for k in ["paper_40.npz","features_40.npz","features_226.npz"]]
    axis(a,20,90,10,"Five-fold accuracy (%)   ·   200 shuffled partitions per row")
    a.boxplot(x,orientation="horizontal",positions=[2,1,0],widths=.38,patch_artist=True,
              whis=(0,100),boxprops=dict(facecolor=".90",color="k"),medianprops=dict(color="k",lw=2),
              capprops=dict(color="k"),whiskerprops=dict(color="k"))
    a.set_yticks([2,1,0],["Original 40, saved","Original 40, refit","NYU 226, saved"])
    for i,r in enumerate(x):
        a.text(r.max()+1.7,2-i,f"{r.mean():.2f}%",va="center",fontsize=12,bbox=dict(fc="white",ec="none",pad=.5))
    a.set_ylim(-.55,2.55)
    save(f,"partitions")

def discordance():
    f,ax=plt.subplots(figsize=(9.4,2.35))
    labels=["Both correct","Windows only","Colab only","Both wrong"]
    colors=[".91",".08",".40","white"]
    x0=[20,23476]
    for row,n in enumerate(["40","226"]):
        d=archive["paired"][n]
        m=d["paired_predictions"] if "paired_predictions" in d else int(n)*(200 if n=="226" else 1)
        w,c=d["correct_only_windows"],d["correct_only_colab"]
        counts=[x0[row]-w,w,c,m-x0[row]-c]
        assert sum(counts)==m and w+c==d["pde_predictions_changed"]
        at=0
        for j,num in enumerate(counts):
            width=num*100/m
            ax.barh(1-row,width,left=at,height=.57,color=colors[j],edgecolor=".12",lw=.9)
            ax.text(at+width/2,1-row,f"{num:,}",ha="center",va="center",fontsize=11.2,
                    color="white" if j in (1,2) else "black",weight="bold")
            at+=width
    axis(ax,0,100,20,"Share of paired predictions (%)   ·   numbers inside bars are counts")
    ax.set_yticks([1,0],["Original 40","NYU 226"])
    ax.set_ylim(-.5,1.45)
    ax.legend([plt.Rectangle((0,0),1,1,fc=c,ec="k",lw=.8) for c in colors],labels,loc="lower center",
              bbox_to_anchor=(.5,1.02),ncol=4,frameon=False,fontsize=11.8,handlelength=1.35,columnspacing=1.5)
    save(f,"agreement")

def jobs():
    f,a=plt.subplots(figsize=(8.7,3.1))
    axis(a,0,100,20,"PDE accuracy (%)   ·   public 40, fixed five-fold partition")
    jobs=hw["native_jobs"]
    assert len(jobs)==50
    models=["EPYC 9V45","EPYC 9V74","EPYC 7763","Xeon 8573C","Xeon 6973P-C","Xeon 6975P-C"]
    for j,cpu in enumerate(models):
        hits=[d for d in jobs if cpu.split()[-1] in d["cpu"]]
        vals={d["scores"]["pde"]["mean"] for d in hits}
        assert len(vals)==1
        v=vals.pop()
        a.hlines(j,0,v,lw=1.4,color=".4")
        a.plot(v,j,"o",ms=8.5,mec="k",mfc="k",mew=1.1)
        a.text(v+3,j,f"{v:g}%    ·    {len(hits)} "+("job" if len(hits)==1 else "jobs"),va="center",fontsize=12,
               bbox=dict(fc="white",ec="none",pad=.4))
    a.set(yticks=range(len(models)),yticklabels=models,ylim=(5.6,-.6))
    save(f,"hosts")

def sparsity():
    f,a=plt.subplots(figsize=(8.3,2.9))
    axis(a,0,100,20,"Participants with both PDE coefficients equal to zero (%)")
    labels=["Original 40, saved","Original 40, refit","NYU 226","Public 40","Public NYU 187"]
    a.set(yticks=range(5),yticklabels=labels,ylim=(4.53,-.53))
    for j,(n,d) in enumerate([(7,40),(7,40),(46,226),(35,40),(169,187)]):
        pct=100*n/d
        a.barh(j,pct,color=".76" if j<3 else ".25",height=.54)
        a.text(pct+2 if pct<70 else pct-2,j,f"{n}/{d}   ({pct:.1f}%)",va="center",
               ha="left" if pct<70 else "right",color="k" if pct<70 else "white",fontsize=12)
    a.axhline(2.5,color=".65",lw=.8)
    save(f,"zero-pairs")

def controls():
    f,axes=plt.subplots(1,2,figsize=(11,3.2),sharey=True,gridspec_kw={"wspace":.27})
    labels=["Reference","NumPy ≤ AVX2","Numba Haswell","Both changes","Two BLAS threads"]
    for j,(ax,n) in enumerate(zip(axes,["40","187"])):
        axis(ax,0,100,20,"PDE accuracy (%)")
        ax.set_xlim(-2,100)
        ax.set(yticks=np.arange(5),yticklabels=labels,ylim=(4.6,-.6))
        ax.set_title("Public 40" if not j else "Public NYU 187",pad=10)
        for i,(k,r) in enumerate(hw["profiles"][n].items()):
            a,b=[r["scores"]["pde"][field] for field in ["mean","loo"]]
            ax.plot([a,b],[i,i],color=".5",lw=1.3)
            ax.plot(b,i,"o",ms=10,mfc="white",mec="black",mew=1.1,clip_on=False)
            ax.plot(a,i,"o",ms=5.8,color="black",clip_on=False)
        ax.axhline(3.5,color=".75",lw=.75)
    f.legend([Line2D([],[],marker="o",mfc=face,ls="",mec="k",ms=size) for face,size in [("k",6),("white",9)]],
             ["Five-fold","Leave-one-out"],bbox_to_anchor=(.86,1.105),loc="lower right",ncol=2,frameon=False)
    save(f,"profiles")

def seeds():
    fig,axes=plt.subplots(1,3,figsize=(10.9,3.2),sharey=True)
    for a,host,title in zip(axes,hw["seed_check"],["Linux x86-64","Linux ARM64","macOS M1"]):
        a.set(xticks=[42,43,44],xlim=(41.65,44.35),ylim=(35,65),yticks=range(35,66,5),xlabel="UMAP seed")
        a.set_title(title,pad=9)
        a.grid(axis="y",color=".86")
        for j,(rule,marker,style) in enumerate([("floor","o","-"),("ceil","^","--")]):
            vals=[r[2] for r in host if r[1]==rule]
            a.plot([42,43,44],vals,marker=marker,ls=style,color="k",lw=1.4,mfc="white" if j==0 else "k",
                   ms=11 if j==0 else 6,label=["Round down","Round up"][j])
    axes[0].set_ylabel("PDE accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,bbox_to_anchor=(.5,1.04),loc="lower center",ncol=2)
    save(fig,"seeds")

def nyu_figures():
    nyu = read("nyu")
    n=nyu["repeats"]
    cases, controls=nyu["participants"],nyu["controls"]
    groups=["all","pde","training_selection","global_selection"]
    titles=["A   All 210 correlations","B   Two PDE coefficients",
            "C   Training-only selection","D   All labels used for selection"]
    f,axes=plt.subplots(2,2,figsize=(10.55,9.4))
    f.subplots_adjust(wspace=.30,hspace=.40)
    for i,(ax,key,title) in enumerate(zip(axes.flat,groups,titles)):
        scores=np.asarray(nyu[key]["scores"])
        x=np.repeat(np.arange(controls+1)/controls,2)
        y=np.ravel(nyu[key]["mean_roc"])
        assert len(scores)==n and np.all(np.diff(y)>=-1e-9)
        area=np.trapezoid(y,x)
        assert abs(area-scores[:,2].mean()) < 1e-8
        ax.set_aspect("equal")
        ax.set(xlim=(-.015,1.015),ylim=(-.015,1.015),xticks=np.arange(0,1.1,.25),yticks=np.arange(0,1.1,.25))
        ax.set_xticklabels(["0",".25",".50",".75","1"])
        ax.set_yticklabels(["0",".25",".50",".75","1"])
        ax.spines["left"].set_visible(True)
        ax.set_title(title,pad=9,fontsize=13)
        ax.plot([0,1],[0,1],ls=(0,(5,4)),color=".38",lw=1.2,zorder=2)
        ax.fill_between(x,0,y,color=".91",zorder=1)
        ax.plot(x,y,lw=2.15,c="k")
        ax.set_xlabel("False positive rate")
        if i%2==0: ax.set_ylabel("True positive rate")
        ax.text(.94,.06,f"Mean AUC  {area:.3f}",ha="right",va="bottom",weight="bold",fontsize=12,
                transform=ax.transAxes,bbox=dict(fc="white",ec="none",pad=2))
    save(f,"roc")
    # Paired within-partition contrasts, on the same performance scale.
    f,axes=plt.subplots(1,2,figsize=(11,3.85))
    f.subplots_adjust(wspace=.31)
    for j,(ax,title,col,scale) in enumerate(zip(axes,["Five-fold accuracy (%)","ROC AUC"],[0,2],[100,1])):
        g=np.asarray(nyu["global_selection"]["scores"])[:,col]*scale
        t=np.asarray(nyu["training_selection"]["scores"])[:,col]*scale
        lower=.30*scale
        upper=.95*scale
        ax.set(xlim=(-.20,1.20),ylim=(lower,upper),xticks=[0,1],
               xticklabels=["All labels","Training only"],yticks=np.arange(.3,.951,.1)*scale)
        ax.grid(axis="y",lw=.9,color=".87")
        ax.plot([0,1],np.vstack([g,t]),color=".45",alpha=.085,lw=.9)
        ax.set_title(title,pad=9)
        for at,vals in [(0,g),(1,t)]:
            s=f"{vals.mean():.2f}%" if not j else f"{vals.mean():.3f}"
            ax.text(at,vals.mean()+scale*.052,s,ha="center",va="center",fontsize=12.5,
                    weight="bold",bbox=dict(fc="white",ec="none",pad=1))
        ax.plot([0,1],[g.mean(),t.mean()],c="k",lw=2.3,marker="o",ms=7,zorder=3)
    save(f,"selection")
    # Dots are means, whiskers cover the middle 95% of partitions.
    f,axes=plt.subplots(1,2,figsize=(11,3.3),sharey=True,gridspec_kw={"wspace":.22})
    for j,ax in enumerate(axes):
        scale=100 if j==0 else 1
        axis(ax,.3*scale,.99*scale,.1*scale,["Accuracy (%)","ROC AUC"][j])
        ax.set_ylim(3.48,-.46)
        ax.set_yticks(range(4),["All correlations","PDE pair","Training only","All labels*"])
        ref=100*123/226 if not j else .5
        ax.axvline(ref,ls=(0,(4,3)),lw=1.3,c=".35")
        for i,key in enumerate(groups):
            v=scale*np.asarray(nyu[key]["scores"])[:,0 if not j else 2]
            lo,hi=np.quantile(v,[.025,.975])
            ax.plot([lo,hi],[i,i],color=".22",lw=1.2,marker="|",markersize=9)
            ax.plot(v.mean(),i,"o",mec="k",mfc="white" if i==3 else "k",ms=7.2,mew=1.35)
            value=f"{v.mean():.2f}" if not j else f"{v.mean():.3f}"
            ax.text(hi+.025*scale,i,value,fontsize=12,va="center",bbox=dict(fc="white",ec="none",pad=.4))
        ax.axhline(2.5,lw=.9,color=".68")
    save(f,"nyu")



if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, help="Optional folder of original public host reports a/ and d/")
    args=parser.parse_args()
    restarts()
    if args.reports:
        umap(args.reports)
    else:
        print("Leaving both published UMAP images intact. See README for optional source reports.")
    variability()
    discordance()
    jobs()
    sparsity()
    controls()
    seeds()

    nyu_figures()
