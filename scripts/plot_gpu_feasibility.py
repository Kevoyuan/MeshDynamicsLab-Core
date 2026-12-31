"""Editorial GPU feasibility summary, measured linear diagnostics only."""
import argparse,json,statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PAPER="#f8faf8";INK="#192c33";MUTED="#52676d";TEAL="#006e73";SLATE="#68778a";AMBER="#c37a36";GRID="#d9e2df"
def plot(root,out):
    first=json.loads((root/"operators.json").read_text())
    warm=json.loads((root/"operators-reverse-warm.json").read_text())
    lin=json.loads((root/"linear-cg.json").read_text())
    a={r["dof"]:r for r in first["cases"]};b={r["dof"]:r for r in warm["cases"]}
    cases=sorted(a); rows=sorted(lin["cases"],key=lambda x:x["dof"])
    passed=sum(r["passed"] for x in rows for r in x["trials"])
    error=max(r["solution_rel_vs_cpu"] for x in rows for r in x["trials"] if r["passed"])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,"axes.labelcolor":MUTED,
                         "xtick.color":MUTED,"ytick.color":MUTED,"svg.fonttype":"none","pdf.fonttype":42})
    fig=plt.figure(figsize=(11.4,7.7),facecolor=PAPER)
    def tx(x,y,s,**kw):fig.text(x,y,s,ha=kw.pop("ha","left"),va=kw.pop("va","center"),**kw)
    def line(x0,y0,x1,y1,color=GRID,lw=1):
        fig.add_artist(Line2D([x0,x1],[y0,y1],transform=fig.transFigure,color=color,linewidth=lw))
    tx(.07,.96,"MESHDYNAMICSLAB   /   GPU FEASIBILITY",fontsize=13,weight="bold",color=TEAL)
    tx(.93,.96,"RTX 4070 SUPER   /   FP64",ha="right",fontsize=10,color=MUTED,weight="bold")
    line(.07,.94,.93,.94,INK,1.5)
    tx(.07,.895,"Keep the linear system on the GPU.",fontsize=25,weight="bold")
    tx(.07,.854,"Identical synthetic FEM tangents; same FP64 math, different execution device.",fontsize=11,color=MUTED)
    for x,num,label,sub in (
        (.07,f"{b[50901]['resident_speedup_vs_best_cpu']:.2f}×","RESIDENT SPARSE ACTION","50,901 DOF · reverse warm run"),
        (.405,f"{rows[-1]['speedup_total']:.2f}×","LINEAR CG INCLUDING TRANSFER","50,901 DOF · block Jacobi"),
        (.75,f"{passed}/{sum(len(r['trials']) for r in rows)}","VALID LINEAR SOLVES",f"Max relative difference {error:.2e}"),
    ):
        tx(x,.779,num,fontsize=33,weight="bold",color=TEAL)
        tx(x,.73,label,fontsize=9.6,weight="bold")
        tx(x,.702,sub,fontsize=8.8,color=MUTED)
    line(.07,.672,.93,.672)
    tx(.07,.641,"01   /   Sparse operator crossover",fontsize=13,weight="bold")
    tx(.07,.61,"CPU best CSC/CSR/BSR vs GPU CSR; ratios >1 favour GPU.",fontsize=9,color=MUTED)
    ax=fig.add_axes([.12,.266,.32,.298],facecolor=PAPER)
    ax.set_xscale("log");ax.set_xlim(.12,20);ax.set_xticks([.2,.5,1,2,5,10,20],["0.2×","0.5×","1×","2×","5×","10×","20×"])
    ax.axvline(1,color=SLATE,lw=1.1,ls="--")
    ax.grid(axis="x",color=GRID);ax.set_axisbelow(True)
    for i,do in enumerate(cases):
        y=len(cases)-1-i
        v0=a[do]["resident_speedup_vs_best_cpu"];v1=b[do]["resident_speedup_vs_best_cpu"];v2=b[do]["roundtrip_speedup_vs_best_cpu"]
        ax.plot([v0,v1],[y-.07,y+.07],color=SLATE,lw=1.5)
        ax.scatter(v0,y-.07,color=SLATE,s=40,marker="o",facecolor=PAPER,zorder=3)
        ax.scatter(v1,y+.07,color=TEAL,s=65,marker="o",zorder=4)
        ax.scatter(v2,y,color=AMBER,s=45,marker="D",zorder=3)
    ax.set_yticks(range(4),[f"{i:,}" for i in reversed(cases)])
    ax.set_ylabel("Free DOF");ax.set_ylim(-.5,3.55)
    ax.spines[:].set_visible(False);ax.tick_params(which="both",length=0,labelsize=9)
    tx(.12,.225,"○ Initial   ● Reverse warm   ◆ Host-vector round trip",fontsize=8.3,color=MUTED)
    tx(.54,.641,"02   /   Linear CG total wall time",fontsize=13,weight="bold")
    tx(.54,.61,"Same block Jacobi; GPU upload and solution download included.",fontsize=9,color=MUTED)
    ax=fig.add_axes([.59,.266,.31,.298],facecolor=PAPER)
    ax.set_xscale("log");ax.set_xlim(40,5000);ax.set_xticks([50,100,300,1000,3000],["50","100","300","1k","3k"])
    ax.grid(axis="x",color=GRID);ax.set_axisbelow(True)
    for i,row in enumerate(rows):
        y=len(rows)-1-i
        vals={k:[r["total_ms"] for r in row["trials"] if r["method"]==k] for k in ("cpu","gpu")}
        med={k:statistics.median(v) for k,v in vals.items()}
        ax.plot([med["cpu"],med["gpu"]],[y,y],color=SLATE,lw=1.5,alpha=.7)
        for k,c,marker in (("cpu",SLATE,"s"),("gpu",TEAL,"o")):
            v=vals[k];m=med[k]
            ax.errorbar(m,y,xerr=[[m-min(v)],[max(v)-m]],fmt=marker,color=c,capsize=2,markersize=7,linewidth=1.2,zorder=3)
        ratio=row.get("speedup_total")
        if ratio:ax.text(5350,y,f"{ratio:.2f}×",va="center",ha="left",weight="bold",color=TEAL if ratio>1 else AMBER,fontsize=10,clip_on=False)
    ax.set_yticks(range(3),[f"{r['dof']:,}" for r in reversed(rows)]);ax.set_ylim(-.55,2.55)
    ax.set_ylabel("Free DOF");ax.spines[:].set_visible(False);ax.tick_params(which="both",length=0,labelsize=9)
    tx(.59,.225,"■ CPU   ● GPU  ·  milliseconds (log scale)",fontsize=8.8,color=MUTED)
    line(.07,.193,.93,.193)
    tx(.07,.161,"GPU startup/JIT cost retained in first linear trial; whiskers show min–max of 3 runs.",fontsize=9.4,color=MUTED)
    tx(.07,.126,"18/18 independently recalculated true residuals ≤10⁻⁸. Small cases lose to CPU.",fontsize=9.4,color=MUTED)
    tx(.07,.092,"Linear systems and sparse actions only; not a full nonlinear or multilevel FEM speedup.",fontsize=9.4,color=MUTED)
    tx(.93,.052,"SOURCE: measured Windows runs · raw JSON",ha="right",fontsize=8.5,color=MUTED)
    for ext in ("png","svg","pdf"):fig.savefig(out.with_suffix("."+ext),dpi=170,facecolor=PAPER)
    plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();plot(a.root,a.out)
