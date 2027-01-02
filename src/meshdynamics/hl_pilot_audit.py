"""Audit a prospective, matched-call XHL topology-primitive exploration pilot.

The two model arms generate only text. Their plans and source are frozen before
independent scoring. A separately authored revision is never counted as a model
arm. Reports distinguish correctness, performance, and quality of evidence.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _cases_from_evaluator(path):
    """Read the frozen literal declaration without executing evaluator code."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CASE_SPECS" for t in node.targets):
            specs = ast.literal_eval(node.value)
            return [x[0] for x in specs]
    raise ValueError("Missing frozen CASE_SPECS declaration")


def audit_round(run, cases, code_hashes, *, min_rows=100_000, gate=.20):
    """Recompute verdict from raw rows and retained exact input/output digests."""
    run = Path(run)
    modes = list(code_hashes)
    _check(len(modes) >= 2 and modes[0] == "baseline", "Baseline required")
    inputs = {}
    expected = set()
    for case in cases:
        _check(isinstance(case,str) and Path(case).name==case, "Invalid case name")
        path = run / (case + ".npy")
        a = np.load(path, allow_pickle=False, mmap_mode="r")
        _check(a.ndim == 2 and a.dtype == np.int64 and a.shape[1] in (2,3,4), "Invalid input array")
        inputs[case] = {"sha256":_sha(path),"n":len(a),"width":a.shape[1]}
        for repeat in range(3 if len(a) >= 100_000 else 1):
            for mode in modes:
                expected.add((case,mode,repeat))
    rows = _json(run / "trials.json")
    seen = {}
    for row in rows:
        key = (row["case"],row["mode"],row["rep"])
        _check(key in expected and key not in seen, "Unexpected or duplicate trial")
        inp = inputs[row["case"]]
        _check(row.get("input_sha256")==inp["sha256"] and row.get("code_sha256")==code_hashes[row["mode"]],"Input or candidate hash mismatch")
        _check(row.get("n")==inp["n"] and row.get("width")==inp["width"],"Input shape mismatch")
        seen[key] = row
    _check(set(seen)==expected, "Incomplete trial grid")
    def valid(row):
        return row.get("exact") is True and _positive(row.get("seconds")) and _positive(row.get("peak_rss_mib")) and row.get("dtype")=="int64" and isinstance(row.get("output_sha256"),str) and len(row["output_sha256"])==64
    report={}
    for mode in modes[1:]:
        per_case=[]
        exact=0
        total=0
        for case in cases:
            reps=range(3 if inputs[case]["n"]>=100_000 else 1)
            old=[seen[case,"baseline",i] for i in reps]
            new=[seen[case,mode,i] for i in reps]
            _check(all(valid(x) for x in old), "Baseline failed; comparison invalid")
            match=[valid(b) and b["output_sha256"]==a["output_sha256"] and b.get("shape")==a.get("shape") for a,b in zip(old,new)]
            exact+=sum(match);total+=len(match)
            if all(match):
                a=statistics.median(x["seconds"] for x in old)
                b=statistics.median(x["seconds"] for x in new)
                per_case.append({"case":case,"rows":inputs[case]["n"],"baseline_s":a,"candidate_s":b,"reduction":1-b/a})
            else:
                per_case.append({"case":case,"rows":inputs[case]["n"],"exact":False})
        targets=[r["reduction"] for r in per_case if r["rows"]>=min_rows and "reduction" in r]
        entire_target_size=sum(i["n"]>=min_rows for i in inputs.values())
        median=statistics.median(targets) if targets else None
        eligible=exact==total and len(targets)==entire_target_size and median is not None and median>=gate
        report[mode]={"exact_trials":exact,"total_trials":total,"median_reduction":median,"eligible":eligible,"per_case":per_case}
    return {"inputs":inputs,"gate":gate,"candidates":report,
            "next_action":"Human review of passing research candidate" if any(r["eligible"] for r in report.values()) else "Reject both; inspect incumbent source and freeze a different mechanism before a new holdout."}


def compare_bundle(bundle):
    """Read actual frozen model responses and the prospective distinct rounds."""
    root=Path(bundle).resolve()
    outputs=root/"outputs";ev=root/"evaluation";rev=root/"revision"
    p=_json(outputs/"plan-freeze.json");u=_json(outputs/"usage-and-freeze.json")
    codes={"baseline":_sha(outputs/"baseline.py")}
    _check(codes["baseline"]==p["baseline"].lower(),"Baseline hash mismatch")
    usage={}
    settings={(r.get("model"),r.get("effort")) for r in u["arms"]}
    _check(len(settings)==1,"Unmatched model settings")
    model,effort=next(iter(settings))
    _check(isinstance(model,str) and bool(model) and isinstance(effort,str) and bool(effort),"Missing model settings")
    for arm in ("plain","xhl"):
        f=u["candidates"][arm]
        for name,key in (("candidate.py","candidate_sha256"),("plan.json","plan_sha256"),("proposal.json","proposal_sha256")):
            _check(_sha(outputs/arm/name)==f[key].lower(),f"Frozen {arm} hash mismatch")
        _check(_sha(outputs/arm/"plan.json")==p["arms"][arm]["plan_sha256"].lower(),"Plan hash mismatch")
        proposal=_json(outputs/arm/"proposal.json")
        _check((outputs/arm/"candidate.py").read_text()==proposal["code"].replace("\r\n","\n"),"Candidate not equal to generated proposal")
        codes[arm]=_sha(outputs/arm/"candidate.py")
        records=[r for r in u["arms"] if r["arm"]==arm]
        _check(len(records)==2 and {r["stage"] for r in records}=={"plan","impl"},"Unequal planned calls")
        for record in records:
            lines=[json.loads(line) for line in (outputs/"logs"/f"{arm}_{record['stage']}_text.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            actual=[x["usage"] for x in lines if x["type"]=="turn.completed"]
            _check(len(actual)==1 and actual[0]==record["usage"] and record["exit_code"]==0,"Model log mismatch")
            _check(not any(x.get("item",{}).get("type") in ("command_execution","tool_call") for x in lines),"Not a text-only comparison")
        _check(all(r["model"]==model and r["effort"]==effort for r in records),"Unmatched model settings")
        usage[arm]={"calls":2,"input_tokens":sum(r["usage"]["input_tokens"] for r in records),"output_tokens":sum(r["usage"]["output_tokens"] for r in records)}
    _check(_sha(ev/"evaluator.py")==(ev/"evaluator.sha256").read_text().split()[0],"Evaluator hash mismatch")
    first=audit_round(ev/"run1",_cases_from_evaluator(ev/"evaluator.py"),codes)
    freeze=_json(rev/"revision-freeze.json")
    for rel,h in freeze["source_sha256"].items():
        path=(rev/rel).resolve()
        _check(root in path.parents and _sha(path)==h,"Revision source hash mismatch")
    codes2={"baseline":codes["baseline"],"structured_control":_sha(rev/"structured_control.py"),"lexsort":_sha(rev/"lexsort_candidate.py")}
    second=audit_round(rev/"run2",_cases_from_evaluator(rev/"evaluator_revision.py"),codes2)
    _check(not {x["sha256"] for x in first["inputs"].values()} & {x["sha256"] for x in second["inputs"].values()},"Holdout input reuse")
    ab=_json(rev/"dev-ablation.json")
    observations=[]
    for case in sorted({r["case"] for r in ab["trials"]}):
        rows=[r for r in ab["trials"] if r["case"]==case]
        old=[r for r in rows if r["mode"]=="structured"];new=[r for r in rows if r["mode"]=="lexsort"]
        _check(len(old)==len(new)==3 and all(r["exact"] is True and _positive(r["seconds"]) for r in rows),"Invalid controlled ablation")
        a=statistics.median(r["seconds"] for r in old);b=statistics.median(r["seconds"] for r in new)
        observations.append({"case":case,"rows":old[0]["n"],"structured_s":a,"lexsort_s":b,"reduction":1-b/a})
    return {"schema":"meshdynamics.xhl.pilot.v1","scope":"One matched two-call TEXT-ONLY model pilot; not a full coding-agent or equal-token study.",
            "model":model,"reasoning_effort":effort,"budget":usage,"excluded_infrastructure_failure":u["excluded_infrastructure_failure"],"round1":first,
            "feedback_round":{"author":"cloud orchestrator, not either model arm","hypothesis":freeze["hypothesis"],"result":second,"ablation":observations},
            "limitations":["Single task and one realization per arm; no statistical model superiority claim.",
                           "XHL explanation fields alone are not mechanism ablations; round1 XHL plan proposed a baseline comparison, not a component-disabled control.",
                           "Future tool-enabled study requires sandboxed candidate writes and more tasks/seeds.",
                           "Topology primitive timing only; no full FEM or default promotion."]}
