"""Generate an evidence-led multi-mesh benchmark figure using actual locked mesh inputs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem, sha256_file

NEWTON="classical_newton_csc_colamd_quad"
CORE="v08_p1_injected"
AMG="v06_external_pyamg_sa_gmres"
PAPER="#f8faf8"; INK="#192c33"; MUTED="#52676d"; TEAL="#006e73"; SLATE="#68778a"; AMBER="#c37a36"; GRID="#d9e2df"
METHODS=((NEWTON,"FEM Newton",SLATE,"s"),(AMG,"PyAMG 5.2.1",AMBER,"^"),(CORE,"MeshDynamicsLab",TEAL,"o"))
FAMILIES=(("tapered","Tapered"),("stepped","Stepped offset"),("warped","Warped & jittered"),("delaunay","Unstructured Delaunay"))

def exterior_edges(cells):
    f=np.concatenate([cells[:,[0,1,2]],cells[:,[0,1,3]],cells[:,[0,2,3]],cells[:,[1,2,3]]])
    f=np.sort(f,axis=1)
    unique,n=np.unique(f,axis=0,return_counts=True)
    b=unique[n==1]
    edges=np.sort(np.concatenate([b[:,[0,1]],b[:,[0,2]],b[:,[1,2]]]),axis=1)
    return np.unique(edges,axis=0)

def mesh_thumbnail(ax,path):
    p=ExplicitMeshProblem.load_npz(path)
    xyz=p.coordinates_m.copy()
    xyz-=xyz.mean(axis=0)
    # Use principal axes only for an illustrative projection; no mesh geometry is altered.
    _,_,vt=np.linalg.svd(xyz,full_matrices=False)
    q=xyz@vt.T
    z=.35*q[:,2]-.18*q[:,0]
    xy=np.column_stack([q[:,0]+.23*q[:,2],q[:,1]+z])
    e=exterior_edges(p.tetra_cells)
    seg=xy[e]
    ax.add_collection(LineCollection(seg,colors=TEAL,linewidths=.32,alpha=.55))
    ax.autoscale();ax.set_aspect("equal");ax.axis("off")

def plot(root,out):
    summary=json.loads((root/"summary.json").read_text())
    manifest=json.loads((root/"manifest.json").read_text())
    trials=json.loads((root/"trials.json").read_text())
    valid=[r for r in trials if r.get("status")=="passed" and r.get("reference_check",{}).get("passed")]
    expected=len(summary)*len(METHODS)*manifest["repeats"]
    paired=[r for r in summary if "speedup_vs_newton" in r]
    if not paired:
        raise RuntimeError("no complete Newton comparisons")
    median=statistics.median(r["speedup_vs_newton"] for r in paired)
    amgp=[r for r in summary if "speedup_vs_amg" in r]
    maxerr=max(r["reference_check"]["max_disp_rel_vs_ref"] for r in valid if r["method"]==CORE)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
       "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED,"svg.fonttype":"none","pdf.fonttype":42})
    fig=plt.figure(figsize=(12,9.1),facecolor=PAPER)
    def tx(x,y,s,**kw): fig.text(x,y,s,ha=kw.pop("ha","left"),va=kw.pop("va","center"),**kw)
    def line(x0,y0,x1,y1,color=GRID,lw=1):
        fig.add_artist(Line2D([x0,x1],[y0,y1],transform=fig.transFigure,color=color,linewidth=lw))
    tx(.065,.961,"MESHDYNAMICSLAB   /   CORE BENCHMARK",fontsize=13,weight="bold",color=TEAL)
    tx(.935,.961,"SYNTHETIC ELASTICITY   /   12 CASES",fontsize=9.5,weight="bold",color=MUTED,ha="right")
    line(.065,.944,.935,.944,color=INK,lw=1.5)
    tx(.065,.904,"One solver. Four mesh families.",fontsize=29,weight="bold")
    tx(.065,.87,"Verified nonlinear equilibrium, measured against conventional FEM Newton and mature AMG.",fontsize=11,color=MUTED)
    for x,num,label,sub in (
        (.065,f"{median:.2f}×","MEDIAN VS FEM NEWTON",f"{len(paired)} paired mesh comparisons"),
        (.38,(f"{statistics.median(r['speedup_vs_amg'] for r in amgp):.2f}×" if amgp else "N/A"),"MEDIAN VS PYAMG",f"{sum(r['speedup_vs_amg']>1 for r in amgp)}/{len(amgp)} faster; {sum(r['speedup_vs_amg']<=1 for r in amgp)} not faster"),
        (.69,f"{len(valid)}/{expected}","VALID SOLVES",f"Max Core relative disp. error {maxerr:.2e}"),
    ):
        tx(x,.805,num,fontsize=34,weight="bold",color=TEAL)
        tx(x,.765,label,fontsize=10,weight="bold")
        tx(x,.741,sub,fontsize=9,color=MUTED)
    line(.065,.715,.935,.715)
    legend=[Line2D([0],[0],color=c,marker=m,markersize=7,lw=1.5,label=l) for _,l,c,m in METHODS]
    fig.legend(handles=legend,loc="center",bbox_to_anchor=(.50,.690),ncol=3,frameon=False,fontsize=10)
    times=[m["median_solver_ms"]/1000 for r in summary for m in r["methods"].values() if m.get("complete")]
    ymin=min(times)*.75; ymax=max(times)*1.45
    for i,(family,label) in enumerate(FAMILIES):
        c=i%2; row=i//2; x=.072+.44*c; top=.665-.25*row
        tx(x,top,label,fontsize=13,weight="bold")
        # Actual exterior mesh of the smallest case in this family; not fictitious illustration.
        entry=next((m for m in manifest["cases"] if m["family"]==family and m["tier"]=="small" and m["status"]=="generated"),None)
        if entry:
            path=root/entry["input"]
            if sha256_file(path)!=entry["sha256"]: raise RuntimeError("thumbnail input digest mismatch")
            mesh_thumbnail(fig.add_axes([x+.248,top-.04,.138,.048],facecolor=PAPER),path)
        rr=sorted([r for r in summary if r["family"]==family and r["dof"] is not None],key=lambda r:r["dof"])
        ax=fig.add_axes([x+.048,top-.190,.342,.145],facecolor=PAPER)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color(GRID)
        ax.set_xscale("log");ax.set_yscale("log");ax.set_xlim(700,13000);ax.set_ylim(ymin,ymax)
        ax.set_xticks([1000,3000,10000],["1k","3k","10k"])
        ticks=[v for v in [.1,.3,1,3,10,30,100] if ymin<=v<=ymax]
        ax.set_yticks(ticks,[str(v) for v in ticks])
        ax.tick_params(axis="both",which="both",labelsize=9,length=0);ax.grid(color=GRID,linewidth=.7,which="major");ax.set_axisbelow(True)
        if c==0:ax.set_ylabel("Solver time (s)",fontsize=9)
        for method,_,color,marker in METHODS:
            data=[r for r in rr if r["methods"][method].get("complete")]
            if data:
                xx=[r["dof"] for r in data]; md=[r["methods"][method]["median_solver_ms"]/1000 for r in data]
                lo=[v-r["methods"][method]["min_solver_ms"]/1000 for v,r in zip(md,data)]
                hi=[r["methods"][method]["max_solver_ms"]/1000-v for v,r in zip(md,data)]
                ax.errorbar(xx,md,yerr=[lo,hi],marker=marker,color=color,lw=1.5,capsize=2,markersize=5)
        if rr:
            last=rr[-1]
            if "speedup_vs_newton" in last:
                tx(x+.39,top-.213,f"{last['speedup_vs_newton']:.2f}× vs Newton · {last['dof']:,} DOF",ha="right",fontsize=8.5,color=TEAL,weight="bold")
        tx(x+.048,top-.213,"Free DOF",fontsize=9,color=MUTED)
    line(.065,.174,.935,.174)
    tx(.065,.146,"Measured cold solver calls: setup + Newton iterations. 3 repeats; whiskers show min–max.",fontsize=10,color=MUTED)
    tx(.065,.119,"Identical synthetic inputs and fixed physical tolerances; every successful run compared to verified Newton reference.",fontsize=9.6,color=MUTED)
    tx(.065,.091,"Solver-only; excludes mesh import/export. Two large cases are slower than PyAMG. No industrial certification.",fontsize=9.6,color=MUTED)
    tx(.935,.062,"SOURCE: public benchmark manifest / trials / summary",ha="right",fontsize=8.5,color=MUTED)
    for ext in ("png","svg","pdf"):
        fig.savefig(out.with_suffix("."+ext),dpi=170,facecolor=PAPER)
    plt.close(fig)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();plot(a.root,a.out)
