import hashlib,json
from pathlib import Path
import numpy as np
import pytest

def make_run(root):
    root.mkdir(exist_ok=True)
    data=np.array([[1,2],[1,2],[3,4]],dtype=np.int64)
    p=root/'tiny.npy';np.save(p,data)
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    code={'baseline':'a'*64,'plain':'b'*64,'xhl':'c'*64}
    rows=[]
    for mode,t in [('baseline',1.),('plain',1.2),('xhl',.5)]:
        rows.append(dict(case='tiny',mode=mode,rep=0,n=3,width=2,input_sha256=h,code_sha256=code[mode],seconds=t,peak_rss_mib=10.,dtype='int64',shape=[2,2],exact=True,output_sha256='e'*64))
    (root/'trials.json').write_text(json.dumps(rows))
    return code,rows

def test_independent_comparison(tmp_path):
    from meshdynamics.hl_pilot_audit import audit_round
    code,_=make_run(tmp_path)
    r=audit_round(tmp_path,['tiny'],code,min_rows=1)
    assert r['candidates']['plain']['eligible'] is False
    assert r['candidates']['xhl']['eligible'] is True
    assert r['candidates']['xhl']['median_reduction']==pytest.approx(.5)

def test_output_hash_mismatch_rejected(tmp_path):
    from meshdynamics.hl_pilot_audit import audit_round
    code,rows=make_run(tmp_path);rows[-1]['output_sha256']='f'*64
    (tmp_path/'trials.json').write_text(json.dumps(rows))
    assert audit_round(tmp_path,['tiny'],code,min_rows=1)['candidates']['xhl']['eligible'] is False

def test_missing_trial_fails_closed(tmp_path):
    from meshdynamics.hl_pilot_audit import audit_round
    code,rows=make_run(tmp_path)
    (tmp_path/'trials.json').write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError,match='Incomplete'):audit_round(tmp_path,['tiny'],code,min_rows=1)

def test_changed_input_hash_rejected(tmp_path):
    from meshdynamics.hl_pilot_audit import audit_round
    code,_=make_run(tmp_path)
    np.save(tmp_path/'tiny.npy',np.ones((3,2),dtype=np.int64))
    with pytest.raises(ValueError,match='hash'):audit_round(tmp_path,['tiny'],code,min_rows=1)
