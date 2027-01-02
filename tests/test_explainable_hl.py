import hashlib
import json
from pathlib import Path
import pytest


def make_bundle(root: Path):
    root.mkdir(exist_ok=True)
    (root/'candidate.py').write_text('def exact_candidate():\n    return True\n')
    (root/'case.npz').write_bytes(b'synthetic input fixture')
    digest=hashlib.sha256((root/'case.npz').read_bytes()).hexdigest()
    (root/'dev.npz').write_bytes(b'distinct development input')
    dev_digest=hashlib.sha256((root/'dev.npz').read_bytes()).hexdigest()
    spec={
        'schema':'meshdynamics.xhl.spec.v1','experiment_id':'exact-pruning',
        'hypothesis':'Conservative bounds eliminate unnecessary checks.',
        'scope':'Synthetic geometry preflight only.',
        'mechanisms':[{'id':'prune','explanation':'A parent bound encloses every child.',
          'source':{'path':'candidate.py','symbol':'exact_candidate'},
          'control':'control','treatment':'treatment'}],
        'invariants':[{'id':'conservative','statement':'No valid candidate is lost.',
          'argument':'Only disjoint parent bounds are pruned.','tests':['test_exact_pairs']}],
        'locked_files':['candidate.py','case.npz','dev.npz'],
        'development_inputs':[{'name':'dev.npz','path':'dev.npz','sha256':dev_digest}],
        'holdout':[{'name':'case.npz','path':'case.npz','sha256':digest,'dof':10000}],
        'gate':{'baseline':'old','candidate':'new','repeats':2,'min_dof':10000,'min_cases':1,
                'min_median_reduction':0.2,'max_regression':0.05,'no_rss_increase':True},
        'limitations':['Only finite, valid input bounds are covered.']
    }
    (root/'spec.json').write_text(json.dumps(spec))
    rows=[]
    for rep in range(2):
        for mode,seconds in [('old',10.),('new',5.)]:
            rows.append({'name':'case.npz','sha256':digest,'mode':mode,'repeat':rep,'dof':10000,
                'seconds':seconds,'peak_rss_mib':100.,'quality':{'n_free_dofs':10000}})
    (root/'trials.json').write_text(json.dumps(rows))
    ab=[]
    for rep in range(2):
        for mode,seconds in [('control',8.),('treatment',5.)]:
            ab.append({'case':'dev.npz','sha256':dev_digest,'mode':mode,'repeat':rep,'seconds':seconds,'quality':{'x':1}})
    (root/'ablation.json').write_text(json.dumps(ab))
    (root/'tests.xml').write_text('<testsuite tests="1" failures="0" errors="0"><testcase name="test_exact_pairs"/></testsuite>')
    return spec


def test_freeze_and_compute_decision(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path)
    result=verify(tmp_path)
    assert result['decision']=='eligible_for_review'
    assert result['metrics']['median_reduction']==pytest.approx(.5)
    assert result['mechanisms'][0]['measured_reduction']==pytest.approx(.375)
    assert result['human_review_required'] is True

def test_mutated_source_fails_integrity(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path)
    (tmp_path/'candidate.py').write_text('different')
    with pytest.raises(ValueError,match='hash'):verify(tmp_path)

def test_quality_mismatch_fails_gate(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path);rows=json.loads((tmp_path/'trials.json').read_text())
    rows[1]['quality']['extra']=True;(tmp_path/'trials.json').write_text(json.dumps(rows))
    assert verify(tmp_path)['decision']=='reject'

def test_missing_trial_fails_closed(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path);rows=json.loads((tmp_path/'trials.json').read_text())
    (tmp_path/'trials.json').write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError,match='trial'):verify(tmp_path)

def test_ablation_and_named_invariant_check_required(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path)
    (tmp_path/'tests.xml').write_text('<testsuite tests="1"><testcase name="different"/></testsuite>')
    assert verify(tmp_path)['decision']=='reject'
    (tmp_path/'ablation.json').unlink()
    with pytest.raises(ValueError,match='ablation'):verify(tmp_path)

def test_no_overwrite_lock_and_path_escape(tmp_path):
    from meshdynamics.explainable_hl import freeze
    spec=make_bundle(tmp_path);freeze(tmp_path)
    with pytest.raises(FileExistsError):freeze(tmp_path)
    (tmp_path/'freeze.json').unlink();spec['locked_files']=['../escape']
    (tmp_path/'spec.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='path'):freeze(tmp_path)


def test_ablation_requires_locked_distinct_dev_hash(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path)
    rows=json.loads((tmp_path/'ablation.json').read_text())
    rows[0]['sha256']='f'*64
    (tmp_path/'ablation.json').write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='ablation input hash'):verify(tmp_path)

def test_performance_gate_and_unsupported_mechanism_reject(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path)
    rows=json.loads((tmp_path/'trials.json').read_text())
    for r in rows:
        if r['mode']=='new':r['seconds']=9.5
    (tmp_path/'trials.json').write_text(json.dumps(rows))
    a=json.loads((tmp_path/'ablation.json').read_text())
    for r in a:
        if r['mode']=='treatment':r['seconds']=9
    (tmp_path/'ablation.json').write_text(json.dumps(a))
    result=verify(tmp_path)
    assert result['decision']=='reject'
    assert not result['gates']['median_reduction']
    assert not result['gates']['ablation_support']

def test_retrospective_record_cannot_claim_prospective(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify,explain
    spec=make_bundle(tmp_path);spec['chronology']='retrospective'
    (tmp_path/'spec.json').write_text(json.dumps(spec));freeze(tmp_path)
    result=verify(tmp_path)
    assert result['chronology']=='retrospective'
    assert 'retrospective' in explain(result)

def test_duplicate_named_skipped_test_does_not_pass_invariant(tmp_path):
    from meshdynamics.explainable_hl import freeze,verify
    make_bundle(tmp_path);freeze(tmp_path)
    (tmp_path/'tests.xml').write_text('<testsuite><testcase classname="a" name="test_exact_pairs"/><testcase classname="b" name="test_exact_pairs"><skipped/></testcase></testsuite>')
    assert not verify(tmp_path)['gates']['invariant_tests']

def test_plan_freeze_and_feedback(tmp_path):
    from meshdynamics.explainable_hl import freeze_plan,freeze,verify,feedback
    make_bundle(tmp_path)
    plan={"schema":"meshdynamics.xhl.plan.v1","hypothesis":"Conservative bounds prune.",
          "mechanism":"Disjoint parent bounds exclude children.","invariant":"No intersecting pair lost.",
          "control":"no pruning","treatment":"pruning","prediction":"20% lower median time",
          "budget":{"max_rounds":2,"max_wall_s":240}}
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    lock=freeze_plan(tmp_path)
    assert lock["plan_sha256"]==hashlib.sha256((tmp_path/'plan.json').read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):freeze_plan(tmp_path)
    freeze(tmp_path)
    result=verify(tmp_path)
    assert result["plan_bound"]
    assert feedback(result)["next_action"]=="human_review"
    rows=json.loads((tmp_path/'trials.json').read_text())
    rows[1]['quality']['changed']=True
    (tmp_path/'trials.json').write_text(json.dumps(rows))
    review=feedback(verify(tmp_path))
    assert review["next_action"]=="retain_incumbent"
    assert "quality_equal" in review["failed_gates"]
    assert review["failed_cases"]==["case.npz"]
    (tmp_path/'plan.json').write_text(json.dumps({**plan,"control":"changed"}))
    with pytest.raises(ValueError,match="Plan hash mismatch"):verify(tmp_path)
