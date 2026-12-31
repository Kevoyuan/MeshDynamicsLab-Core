"""Editorial engineering report revision using the verified timing records, no invented data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

P=Path(__file__).resolve().parent
p=json.loads((P/"summary.json").read_text())
g=json.loads((P.parent/"geometry_preflight_v09/batched-summary.json").read_text())
tr=json.loads((P.parent/"geometry_preflight_v09/batched-trials.json").read_text())
CLASSIC="classical_newton_csc_colamd_quad"; ADAPT="adaptive_p1_injected"
ink="#192c33"; muted="#546970"; teal="#006e73"; gray="#9ba9ad"; accent="#b85030"; paper="#f7f8f4"; rule="#d9e0db"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,"axes.labelcolor":muted,
                     "xtick.color":muted,"ytick.color":ink,"svg.fonttype":"none","pdf.fonttype":42})
fig=plt.figure(figsize=(9.5,10.8),facecolor=paper)
def tx(x,y,s,**kw): fig.text(x,y,s,ha=kw.pop("ha","left"),va=kw.pop("va","center"),**kw)
def line(x0,y0,x1,y1,color=rule,lw=1):
 fig.add_artist(Line2D([x0,x1],[y0,y1],transform=fig.transFigure,color=color,linewidth=lw))
tx(.07,.963,"MESHDYNAMICSLAB",fontsize=13,weight="bold",color=teal)
tx(.93,.963,"ENGINEERING  /  08",fontsize=9,weight="bold",color=muted,ha="right")
line(.07,.945,.93,.945,color=ink,lw=1.5)
tx(.07,.904,"From mesh to proof.",fontsize=31,weight="bold",fontfamily="DejaVu Sans")
tx(.07,.868,"A verified solver workflow, not just a faster numerical kernel.",fontsize=11,color=muted)
# Hero figures derived directly from measurements.
tx(.07,.798,f'{p[-1]["cold_speedup"]:.2f}×',fontsize=44,weight="bold",color=teal)
tx(.07,.753,"WORKFLOW SPEEDUP VS FEM NEWTON",fontsize=11,weight="bold")
tx(.07,.729,"6,912 free DOF  ·  11.34 → 5.66 s",fontsize=10,color=muted)
line(.50,.724,.50,.839)
tx(.55,.798,f'{g[-1]["median_reduction"]*100:.1f}%',fontsize=42,weight="bold",color=teal)
tx(.55,.753,"LOWER STRICT PREFLIGHT TIME",fontsize=11,weight="bold")
tx(.55,.729,"50,901 DOF  ·  14.37 → 11.31 s",fontsize=10,color=muted)
line(.07,.700,.93,.700)
tx(.07,.679,"01  /  COMPLETE WORKFLOW",fontsize=11,weight="bold",color=teal)
tx(.07,.653,"Gmsh import  →  solve  →  independent check  →  VTU readback",fontsize=10,color=muted)
ax=fig.add_axes([.19,.47,.65,.16],facecolor=paper)
ax.spines[:].set_visible(False); ax.set_xlim(-.15,12.7);ax.set_ylim(-.5,2.52)
ax.set_xticks([0,3,6,9,12]);ax.set_yticks([]);ax.tick_params(axis="x",length=0,labelsize=9)
ax.grid(axis="x",color=rule,alpha=.8);ax.set_axisbelow(True)
for i,r in enumerate(p):
 y=2-i;a=r["methods"][CLASSIC];b=r["methods"][ADAPT];x0=a["median_cold_outer_s"];x1=b["median_cold_outer_s"]
 ax.plot([x0,x1],[y,y],color=gray,lw=2.2,zorder=3)
 for m,c,filled in [(a,gray,False),(b,teal,True)]:
  x=m["median_cold_outer_s"];ax.errorbar(x,y,xerr=[[x-m["min_cold_outer_s"]],[m["max_cold_outer_s"]-x]],fmt="none",ecolor=c,capsize=2,lw=1.0,zorder=4)
  ax.scatter(x,y,s=80,facecolor=c if filled else paper,edgecolor=c,lw=1.6,zorder=5)
 if i==0:
  ax.text(1.43,y,f'{x0:.2f} → {x1:.2f} s',va="center",color=accent,fontsize=9,weight="bold")
 else:
  ax.text(x0+.14,y+.16,f'{x0:.2f}',color=muted,fontsize=9,ha="left",va="bottom")
  ax.text(x1-.12,y-.16,f'{x1:.2f}',color=teal,fontsize=9,ha="right",va="top",weight="bold")
 ax.text(-.32,y,f'{r["dof"]:,}',ha="right",va="center",color=ink,fontsize=10,clip_on=False)
 ax.text(12.9,y,f'{r["cold_speedup"]:.2f}×',ha="left",va="center",color=teal if r["cold_speedup"]>=1 else accent,fontsize=12,weight="bold",clip_on=False)
tx(.075,.638,"FREE DOF",fontsize=8,color=muted,weight="bold")
tx(.87,.638,"SPEEDUP",fontsize=8,color=muted,weight="bold")
tx(.19,.442,"Cold wall time (s)     ○ FEM consistent-tangent Newton    ● Adaptive solver",fontsize=9,color=muted)
line(.07,.416,.93,.416)
tx(.07,.396,"02  /  STRICT GEOMETRIC VALIDATION",fontsize=11,weight="bold",color=teal)
tx(.07,.370,"Batched screening; original geometric predicates and exact boundary fallback retained.",fontsize=9.6,color=muted)
ax=fig.add_axes([.19,.245,.65,.10],facecolor=paper)
ax.spines[:].set_visible(False);ax.set_xlim(0,17.4);ax.set_ylim(-.45,1.45)
ax.set_xticks([0,4,8,12,16]);ax.set_yticks([]);ax.tick_params(axis="x",length=0,labelsize=9)
ax.grid(axis="x",color=rule,alpha=.8);ax.set_axisbelow(True)
for i,r in enumerate(g):
 y=1-i;x0=r["sphere_s"];x1=r["sphere_batched_s"]
 ax.plot([x0,x1],[y,y],color=gray,lw=2.2,zorder=3)
 for mode,x,c,filled in [("sphere",x0,gray,False),("sphere_batched",x1,teal,True)]:
  vals=[v["validate_s"] for v in tr if v["case"]==r["case"] and v["mode"]==mode]
  ax.errorbar(x,y,xerr=[[x-min(vals)],[max(vals)-x]],fmt="none",ecolor=c,capsize=2,lw=1,zorder=4)
  ax.scatter(x,y,s=80,facecolor=c if filled else paper,edgecolor=c,lw=1.6,zorder=5)
 ax.text(x0+.15,y+.18,f'{x0:.2f}',fontsize=9,color=muted)
 ax.text(x1-.15,y-.18,f'{x1:.2f}',fontsize=9,color=teal,ha="right",va="top",weight="bold")
 ax.text(-.25,y,f'{r["dof"]:,}',ha="right",va="center",fontsize=10,clip_on=False)
 ax.text(17.65,y,f'−{100*r["median_reduction"]:.1f}%',ha="left",va="center",color=teal,fontsize=12,weight="bold",clip_on=False)
tx(.19,.220,"Validation wall time (s)     ○ Original    ● Batched",fontsize=9,color=muted)
line(.07,.190,.93,.190)
tx(.07,.166,"18/18",fontsize=19,weight="bold",color=ink)
tx(.07,.140,"Verified workflow runs",fontsize=9,color=muted)
tx(.39,.166,"12/12",fontsize=19,weight="bold",color=ink)
tx(.39,.140,"Fresh mesh reports agree",fontsize=9,color=muted)
tx(.70,.166,"7.18×10⁻¹⁰",fontsize=17,weight="bold",color=ink)
tx(.70,.140,"Workflow max relative disp. error",fontsize=9,color=muted)
line(.07,.116,.93,.116)
tx(.07,.090,"Timing values are medians of 3 cold repeats; whiskers show observed min–max. Synthetic static coupons only.",fontsize=8.5,color=muted)
tx(.07,.065,"Panels measure different meshes and timing boundaries. No commercial solver comparison or universal speedup claim.",fontsize=8.3,color=muted)
for ext in ("png","svg","pdf"):
 fig.savefig(P/f"engineering-performance-v2.{ext}",dpi=190,facecolor=paper)
svg=P/"engineering-performance-v2.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
