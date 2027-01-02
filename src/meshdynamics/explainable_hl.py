"""Evidence contract for explainable heuristic-learning experiments.

A local freeze binds an explanation, candidate sources and holdout inputs.
Verification recomputes decisions from measured trials, controlled ablations
and named regression tests. It cannot certify mathematical arguments, authorship,
a genuinely unseen holdout, or the chronology of a retrospectively created record.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET


def _path(root, rel):
    if not isinstance(rel,str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"Unsafe bundle path: {rel!r}")
    p=(root/rel).resolve()
    if root not in p.parents:raise ValueError(f"Unsafe bundle path: {rel!r}")
    return p


def _hash(p):
    if not p.is_file():raise ValueError(f"Missing evidence file: {p.name}")
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def _json(p):
    if not p.is_file():raise ValueError(f"Missing evidence: {p.name}")
    return json.loads(p.read_text(encoding="utf-8"),parse_constant=lambda token:(_ for _ in ()).throw(ValueError(f"Invalid JSON number {token}")))


def _require(cond,msg):
    if not cond:raise ValueError(msg)


def _text(x):return isinstance(x,str) and bool(x.strip())


def _positive(x):return type(x) in (int,float) and math.isfinite(x) and x>0


def _fraction(x):return type(x) in (int,float) and math.isfinite(x) and 0<=x<=1


def _validate_spec(root,s):
    _require(isinstance(s,dict) and s.get("schema")=="meshdynamics.xhl.spec.v1","Invalid spec schema")
    for k in ("experiment_id","hypothesis","scope"):_require(_text(s.get(k)),f"Missing {k}")
    _require(s.get("chronology","prospective") in ("prospective","retrospective"),"Invalid chronology")
    files=s.get("locked_files")
    _require(isinstance(files,list) and bool(files) and all(_text(x) for x in files),"Missing locked files")
    _require(len(set(files))==len(files),"Duplicate locked file")
    for f in files:_hash(_path(root,f))
    for section in ("mechanisms","invariants"):
        rows=s.get(section)
        _require(isinstance(rows,list) and bool(rows),f"Missing {section}")
        ids=set()
        for row in rows:
            _require(isinstance(row,dict) and _text(row.get("id")) and row["id"] not in ids,f"Invalid {section} id")
            ids.add(row["id"])
            if section=="mechanisms":
                for k in ("explanation","control","treatment"):_require(_text(row.get(k)),f"Incomplete mechanism {row['id']}")
                _require(row["control"]!=row["treatment"],"Ablation must use different variants")
                src=row.get("source",{})
                _require(isinstance(src,dict) and src.get("path") in files and _text(src.get("symbol")),"Mechanism source must be locked")
                _require(src["symbol"] in _path(root,src["path"]).read_text(encoding="utf-8"),"Mechanism symbol not found")
            else:
                for k in ("statement","argument"):_require(_text(row.get(k)),f"Incomplete invariant {row['id']}")
                tests=row.get("tests")
                _require(isinstance(tests,list) and bool(tests) and all(_text(x) for x in tests),"Invariant needs named tests")
    h=s.get("holdout")
    _require(isinstance(h,list) and bool(h),"Missing holdout declarations")
    names=set();digests=set()
    for c in h:
        _require(isinstance(c,dict) and _text(c.get("name")) and c["name"] not in names,"Duplicate or invalid holdout name")
        names.add(c["name"])
        _require(c.get("path") in files,"Holdout input must be locked")
        digest=_hash(_path(root,c["path"]))
        _require(digest==c.get("sha256") and digest not in digests,"Holdout hash mismatch or duplicate input")
        digests.add(digest)
        _require(type(c.get("dof")) is int and c["dof"]>0,"Invalid declared DOF")
    dev=s.get("development_inputs")
    _require(isinstance(dev,list) and bool(dev),"Missing development inputs for ablation")
    dev_names=set()
    for c in dev:
        _require(isinstance(c,dict) and _text(c.get("name")) and c["name"] not in names and c["name"] not in dev_names,"Duplicate or invalid development input")
        dev_names.add(c["name"])
        _require(c.get("path") in files,"Development input must be locked")
        digest=_hash(_path(root,c["path"]))
        _require(digest==c.get("sha256") and digest not in digests,"Development input hash mismatch or holdout contamination")
    g=s.get("gate",{})
    _require(isinstance(g,dict) and _text(g.get("baseline")) and _text(g.get("candidate")) and g["baseline"]!=g["candidate"],"Invalid comparison variants")
    for k in ("repeats","min_dof","min_cases"):_require(type(g.get(k)) is int and g[k]>0,f"Invalid gate {k}")
    for k in ("min_median_reduction","max_regression"):_require(_fraction(g.get(k)),f"Invalid gate {k}")
    _require(type(g.get("no_rss_increase")) is bool,"Invalid RSS gate")
    _require(isinstance(s.get("limitations"),list) and bool(s["limitations"]) and all(_text(x) for x in s["limitations"]),"Declare limitations")
    return s


def freeze_plan(bundle):
    """Lock a model-authored hypothesis before candidate implementation begins.

    The caller controls isolation and wall budget. A local hash binds the
    declared plan; it cannot establish a trusted timestamp.
    """
    root=Path(bundle).resolve()
    plan=_json(root/"plan.json")
    _require(isinstance(plan,dict) and plan.get("schema")=="meshdynamics.xhl.plan.v1","Invalid plan schema")
    for field in ("hypothesis","mechanism","invariant","control","treatment","prediction"):
        _require(_text(plan.get(field)),f"Missing plan {field}")
    _require(plan["control"]!=plan["treatment"],"Control and treatment must differ")
    budget=plan.get("budget")
    _require(isinstance(budget,dict) and all(type(budget.get(k)) is int and budget[k]>0 for k in ("max_rounds","max_wall_s")),"Invalid experiment budget")
    lock={"schema":"meshdynamics.xhl.plan-freeze.v1","created_utc":datetime.now(timezone.utc).isoformat(),"plan_sha256":_hash(root/"plan.json")}
    with (root/"plan-freeze.json").open("x",encoding="utf-8") as f:json.dump(lock,f,indent=2,sort_keys=True)
    return lock


def _plan_digest(root):
    provided=(root/"plan.json").exists(),(root/"plan-freeze.json").exists()
    if not any(provided):return None
    _require(all(provided),"Incomplete pre-implementation plan")
    lock=_json(root/"plan-freeze.json")
    digest=_hash(root/"plan.json")
    _require(isinstance(lock,dict) and lock.get("schema")=="meshdynamics.xhl.plan-freeze.v1" and lock.get("plan_sha256")==digest,"Plan hash mismatch")
    return {"plan_sha256":digest,"plan_freeze_sha256":_hash(root/"plan-freeze.json")}


def freeze(bundle):
    """Lock the proposal and files using exclusive creation; no silent re-freeze."""
    root=Path(bundle).resolve()
    s=_validate_spec(root,_json(root/"spec.json"))
    lock={"schema":"meshdynamics.xhl.freeze.v1","created_utc":datetime.now(timezone.utc).isoformat(),
          "spec_sha256":_hash(root/"spec.json"),"files":{f:_hash(_path(root,f)) for f in s["locked_files"]}}
    plan=_plan_digest(root)
    if plan is not None:lock["plan"]=plan
    with (root/"freeze.json").open("x",encoding="utf-8") as f:json.dump(lock,f,indent=2,sort_keys=True,allow_nan=False)
    return lock


def _test_evidence(root,s):
    xml=root/"tests.xml"
    _hash(xml);tree=ET.parse(xml)
    rows=tree.findall(".//testcase")
    failures=any(r.find(tag) is not None for r in rows for tag in ("failure","error"))
    out=[]
    for inv in s["invariants"]:
        checks=[]
        for name in inv["tests"]:
            matches=[r for r in rows if r.get("name")==name or (r.get("name") or "").startswith(name+"[")]
            ok=bool(matches) and all(all(r.find(tag) is None for tag in ("failure","error","skipped")) for r in matches)
            checks.append({"test":name,"passed":ok,"matched":len(matches)})
        out.append({"id":inv["id"],"statement":inv["statement"],"argument":inv["argument"],"checks":checks,"passed":all(x["passed"] for x in checks)})
    return out, not failures and all(x["passed"] for x in out)


def _ablation_evidence(root,s,holdout_names,holdout_hashes):
    rows=_json(root/"ablation.json")
    _require(isinstance(rows,list) and bool(rows),"Missing ablation trial rows")
    result=[]
    dev={c["name"]:c["sha256"] for c in s["development_inputs"]}
    for mech in s["mechanisms"]:
        modes=(mech["control"],mech["treatment"])
        selected=[r for r in rows if isinstance(r,dict) and r.get("mode") in modes]
        _require(bool(selected),"Missing ablation for "+mech["id"])
        _require(all(_text(r.get("case")) and r["case"] not in holdout_names and r.get("sha256") not in holdout_hashes and type(r.get("repeat")) is int and r["repeat"]>=0 and _positive(r.get("seconds")) and isinstance(r.get("quality"),dict) and bool(r["quality"]) for r in selected),"Invalid ablation rows or holdout contamination")
        _require(all(r["case"] in dev and r.get("sha256")==dev[r["case"]] for r in selected),"Invalid ablation input hash")
        keys=[(r["case"],r["mode"],r["repeat"]) for r in selected]
        _require(len(keys)==len(set(keys)),"Duplicate ablation trial")
        case_ids=sorted(set(r["case"] for r in selected));reductions=[];each=[]
        for case in case_ids:
            a=[r for r in selected if r["case"]==case and r["mode"]==modes[0]]
            b=[r for r in selected if r["case"]==case and r["mode"]==modes[1]]
            _require(len(a)>=2 and sorted(r["repeat"] for r in a)==sorted(r["repeat"] for r in b),"Unpaired ablation trial")
            same=all(r["quality"]==a[0]["quality"] for r in a+b)
            old=statistics.median(r["seconds"] for r in a);new=statistics.median(r["seconds"] for r in b)
            reductions.append(1-new/old);each.append({"case":case,"control_s":old,"treatment_s":new,"quality_equal":same})
        result.append({"id":mech["id"],"explanation":mech["explanation"],"source":mech["source"],
                       "control":modes[0],"treatment":modes[1],"measured_reduction":statistics.median(reductions),
                       "quality_equal":all(x["quality_equal"] for x in each),"cases":each})
    return result,all(r["quality_equal"] and r["measured_reduction"]>0 for r in result)


def verify(bundle):
    """Recompute gate from raw measurements; never accept claimed aggregates."""
    root=Path(bundle).resolve();s=_json(root/"spec.json");lock=_json(root/"freeze.json")
    _require(isinstance(s,dict) and isinstance(lock,dict) and lock.get("schema")=="meshdynamics.xhl.freeze.v1" and lock.get("spec_sha256")==_hash(root/"spec.json"),"Spec hash mismatch")
    plan=_plan_digest(root)
    _require(lock.get("plan")==plan,"Plan lock mismatch")
    files=lock.get("files")
    _require(isinstance(files,dict) and isinstance(s.get("locked_files"),list) and set(files)==set(s["locked_files"]),"Locked file inventory mismatch")
    for p,h in files.items():_require(_hash(_path(root,p))==h,f"Source hash mismatch: {p}")
    s=_validate_spec(root,s)
    g=s["gate"];rows=_json(root/"trials.json");cases={c["name"]:c for c in s["holdout"]}
    _require(isinstance(rows,list),"Invalid trial records")
    expected={(c,m,r) for c in cases for m in (g["baseline"],g["candidate"]) for r in range(g["repeats"])}
    seen=set()
    for r in rows:
        _require(isinstance(r,dict),"Malformed trial")
        name,mode,rep=r.get("name"),r.get("mode"),r.get("repeat")
        _require(_text(name) and _text(mode) and type(rep) is int,"Malformed trial key")
        key=(name,mode,rep)
        _require(key in expected and key not in seen,"Unexpected/duplicate trial")
        seen.add(key);c=cases[name]
        _require(r.get("sha256")==c["sha256"] and r.get("dof")==c["dof"],"Trial input hash or DOF mismatch")
        _require(_positive(r.get("seconds")) and _positive(r.get("peak_rss_mib")) and isinstance(r.get("quality"),dict) and r["quality"].get("n_free_dofs")==c["dof"],"Invalid trial metrics or report")
    _require(seen==expected,"Incomplete trial grid")
    per=[]
    for name,c in cases.items():
        rr=[r for r in rows if r["name"]==name]
        a=[r for r in rr if r["mode"]==g["baseline"]];b=[r for r in rr if r["mode"]==g["candidate"]]
        old=statistics.median(r["seconds"] for r in a);new=statistics.median(r["seconds"] for r in b)
        per.append({"name":name,"dof":c["dof"],"baseline_s":old,"candidate_s":new,"reduction":1-new/old,
                    "baseline_rss":max(r["peak_rss_mib"] for r in a),"candidate_rss":max(r["peak_rss_mib"] for r in b),
                    "quality_equal":all(r["quality"]==rr[0]["quality"] for r in rr)})
    targets=[r for r in per if r["dof"]>=g["min_dof"]]
    _require(len(targets)>=g["min_cases"],"Insufficient target trials")
    median=statistics.median(r["reduction"] for r in targets)
    inv,inv_ok=_test_evidence(root,s)
    mech,ablation_ok=_ablation_evidence(root,s,set(cases),{c["sha256"] for c in cases.values()})
    gates={"source_and_input_hashes":True,"quality_equal":all(r["quality_equal"] for r in per),
           "median_reduction":median>=g["min_median_reduction"],"no_regression":all(r["reduction"]>=-g["max_regression"] for r in targets),
           "rss":not g["no_rss_increase"] or all(r["candidate_rss"]<=r["baseline_rss"] for r in targets),
           "invariant_tests":inv_ok,"ablation_support":ablation_ok}
    return {"schema":"meshdynamics.xhl.result.v1","experiment_id":s["experiment_id"],"scope":s["scope"],
            "hypothesis":s["hypothesis"],"chronology":s.get("chronology","prospective"),
            "plan_bound":plan is not None,"human_review_required":True,"decision":"eligible_for_review" if all(gates.values()) else "reject",
            "gates":gates,"metrics":{"median_reduction":median,"n_trials":len(rows),"n_cases":len(cases),"target_cases":len(targets)},
            "cases":per,"mechanisms":mech,"invariants":inv,"limitations":s["limitations"],
            "evidence_sha256":{f:_hash(root/f) for f in ("spec.json","freeze.json","trials.json","ablation.json","tests.xml")}}


def explain(result):
    lines=[f"# Explainable HL | {result['experiment_id']}","",f"**Decision:** {result['decision']} (human review required).",
           f"**Scope:** {result['scope']}",f"**Chronology:** {result['chronology']}",f"**Hypothesis:** {result['hypothesis']}","",
           "## Mechanisms and controlled observations"]
    for m in result["mechanisms"]:
        lines += [f"- **{m['id']}** — {m['explanation']}",f"  - Source: `{m['source']['path']}:{m['source']['symbol']}`",
                  f"  - Ablation ({m['control']} → {m['treatment']}): median time saved {100*m['measured_reduction']:.1f}%; quality equality {m['quality_equal']}."]
    lines += ["","## Invariants (arguments require review)"]
    for inv in result["invariants"]:
        lines += [f"- **{inv['statement']}** {inv['argument']}",f"  - Regression check: {inv['passed']}."]
    lines += ["","## Holdout",f"Target median time saved: {100*result['metrics']['median_reduction']:.1f}%; {result['metrics']['n_trials']} trials.",
              *[f"- {r['name']} ({r['dof']:,} DOF): {r['baseline_s']:.3f}s → {r['candidate_s']:.3f}s; report equality {r['quality_equal']}." for r in result["cases"]],
              "","## Gates",*[f"- {name}: {'PASS' if ok else 'FAIL'}" for name,ok in result["gates"].items()],
              "","## Limitations",*[f"- {l}" for l in result["limitations"]],
              "- Hashes and tests bind evidence; they do not prove the natural-language argument or prove the holdout was inaccessible to the agent.",""]
    return "\n".join(lines)


def feedback(result):
    """Machine-readable evidence for the next round; never promote automatically."""
    failed=[name for name,ok in result["gates"].items() if not ok]
    # Do not generate a recipe or a new numerical tolerance from holdout data.
    # Return only diagnostic evidence; a subsequent round requires fresh holdout.
    return {"schema":"meshdynamics.xhl.feedback.v1",
            "experiment_id":result["experiment_id"],"decision":result["decision"],
            "next_action":"human_review" if not failed else "retain_incumbent",
            "failed_gates":failed,
            "failed_cases":[c["name"] for c in result["cases"] if not c["quality_equal"]],
            "mechanisms_without_support":[m["id"] for m in result["mechanisms"] if not m["quality_equal"] or m["measured_reduction"]<=0],
            "metrics":result["metrics"],"evidence_sha256":result["evidence_sha256"],
            "next_round_requirements":["keep equations, tolerances, scorer and incumbent fixed",
                "derive a falsifiable hypothesis from development evidence",
                "freeze a fresh plan and use a new independent holdout"],
            "human_review_required":True}


def add_hl_subparser(sub):
    p=sub.add_parser("hl",help="Freeze, verify and explain heuristic-learning evidence.")
    commands=p.add_subparsers(dest="hl_command",required=True)
    for name in ("plan","freeze","verify","explain","compare","feedback"):
        q=commands.add_parser(name);q.add_argument("--bundle",type=Path,required=True)


def run_hl(args):
    try:
        if args.hl_command=="plan":print(json.dumps(freeze_plan(args.bundle),indent=2));return 0
        if args.hl_command=="freeze":print(json.dumps(freeze(args.bundle),indent=2));return 0
        if args.hl_command=="compare":
            from .hl_pilot_audit import compare_bundle
            print(json.dumps(compare_bundle(args.bundle),indent=2,allow_nan=False))
            return 0
        result=verify(args.bundle)
        print(explain(result) if args.hl_command=="explain" else json.dumps(feedback(result) if args.hl_command=="feedback" else result,indent=2,allow_nan=False))
        return 0 if result["decision"]=="eligible_for_review" else 2
    except (ValueError,OSError,ET.ParseError,TypeError,KeyError) as exc:
        print(f"HL evidence verification failed: {exc}",file=__import__("sys").stderr)
        return 2
