"""Read-only check of S3-04 delivery. No access above work/."""
from pathlib import Path
import os,hashlib,json,re
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
assert __debug__
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def obj(p):return json.loads(p.read_text('utf8'))
def tab(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
def verify_index(base,files):
    for name,s in files.items():
        p=(base/name).resolve()
        assert p.is_relative_to(D) and sha(p)==s,name
for base in (D,D/'verified'):
    verify_index(D,obj(base/'preregister.json')['code'])
    verify_index(base,obj(base/'submission.json')['files'])
    check=obj(base/'evaluation/receipt.json')
    assert check['submission_sha256']==sha(base/'submission.json')
    assert check['n_checks']==142 and not check['mismatches']
    verify_index(base/'evaluation',check['files'])
rc=obj(D/'verified/agreement.json')
assert rc['initial']==sha(D/'submission.json') and rc['repeat']==sha(D/'verified/submission.json')
assert rc['warmup_code']==sha(D/'recheck.py') and all(rc['matches'].values())
r=obj(D/'verified/resource.json')
assert r['before']==r['after'] and all(v['num_threads']==1 for v in r['before'])
assert tab('verified/failures').empty and list(tab('failures').stage)==['threads']
a=D/'diagnostics'
verify_index(a,obj(a/'receipt.json')['files'])
ip=obj(a/'inputs.json')
assert ip['submission']==rc['initial'] and ip['plan']==sha(a/'plan.md') and ip['code']==sha(a/'check.py')
assert tab('diagnostics/failures').empty and len(tab('diagnostics/direct'))==30
assert tab('access').query("stage=='nominal' and check=='ok'").shape[0]==60
assert tab('graphs').g.tolist()==[25,32,33,*range(26,32),34,*range(35,55)]
assert tab('graphs').ok.all()
m=tab('members')
s=tab('nodes')
e=tab('envelope')
p=tab('matched')
t=tab('totals')
assert len(m)==18128 and not m.duplicated(['g','member1']).any() and m.columns.is_unique
assert (len(s),len(e),len(p))==(4830,550,1000)
assert not s.duplicated(['g','node0']).any() and not p.duplicated(['g','control','end_member1']).any()
assert not e.duplicated(['g','q','scenario']).any()
assert tab('invariance').ok.all() and len(tab('invariance'))==30
assert (m.member1==m.member0+1).all() and ((m.a1==m.a0+1)&(m.b1==m.b0+1)).all()
assert ((e.stay+e.leave==e.old)&(e.stay+e.enter==e.new)&
        (e.enter+e.leave+e.stay+e.neither==e.low)&(e.low+e.nonlow==e.n)).all()
assert tuple(t[(t.family=='ALL')&(t.group=='all')][['n','low','both75']].values[0])==(53488,4977,105)
assert m.low.sum()==3347 and m.blind_U.sum()==99 and m.blind_S5.sum()==3
assert set(zip(m[m.blind_S5].g,m[m.blind_S5].member1))=={(25,474),(26,222),(26,426)}
assert (m.blind_drop2&m.blind_U).sum()==36 and m.blind_drop2.sum()==47
assert np.allclose(m.fit2_um,m.D*np.sqrt(2)*1.25)
assert np.allclose(m.S5_sq_um2,m.S5_um**2)
assert np.allclose(m.S5_sq_um2,m.fit2_um**2+m.drop2_um**2)
lib=obj(D/'library.json')
assert lib['complete'] and [item['g'] for item in lib['graphs']]==list(range(25,35))
allowed=set('g F_N load_id free0 free1 xyz_m row_by_node0 z_order0 xyz_rows0 station_node0 station_node1 station_rank1 member0 member1 member_role conn0 conn1 lower0 lower1 strain_rows0 strain_coef_per_m U_m_per_N w_primary w_mech'.split())
for item in lib['graphs']:
    path=D/item['file']
    assert item['sha256']==sha(path)
    g=item['g']
    h=m[m.g==g]
    nodes=s[s.g==g]
    assert item['max_scalars']==12*((35*item['nZ']+99)//100)
    with np.load(path,allow_pickle=False) as x:
        assert set(x.files)==allowed and list(x['load_id'])==['C06','WX','WY','AY','skew30','skew45','skew60']
        assert np.allclose(np.linalg.norm(x['F_N'][:,1:],axis=0),np.linalg.norm(x['F_N'][:,1]),rtol=1e-12)
        assert np.array_equal(x['conn1'],h[['a1','b1']].values)
        assert np.array_equal(x['member_role'],h.role.values)
        assert np.allclose(x['xyz_m'],nodes[['x_m','y_m','z_m']],atol=1e-12)
        assert np.array_equal(x['row_by_node0']<0,nodes[['fix_X','fix_Y','fix_Z']].values)
        assert np.array_equal(x['free0'][x['xyz_rows0']],x['station_node0'][:,None]*3+np.arange(3))
        assert np.array_equal(x['free0'][x['z_order0']],x['station_node0']*3+2)
        assert np.array_equal(x['lower1'],h[h.role=='lower_chord'].member1.values)
        for role in h.role.unique():
            ix=h.role.values==role
            for key in ['w_primary','w_mech']:
                assert abs(x[key][ix].sum()-1/30)<1e-13
        ends=x['conn0'][x['lower0']]
        loc=x['row_by_node0'][ends].reshape(-1,6)
        assert np.array_equal(loc,x['strain_rows0'])
        d=x['xyz_m'][ends[:,1]]-x['xyz_m'][ends[:,0]]
        a=np.c_[-d,d]/(d**2).sum(axis=1)[:,None]
        assert np.allclose(x['strain_coef_per_m'],np.where(loc<0,0,a),rtol=1e-12,atol=1e-12)
for name in ['README.md','mechanism.md']:
    for url in re.findall(r'\]\(([^)]+)\)',(D/name).read_text('utf8')):
        p=(D/url.split('#')[0]).resolve()
        assert p.is_relative_to(D) and p.is_file(),url
if (D/'delivery.json').is_file():
    verify_index(D,obj(D/'delivery.json')['files'])
print('OK | 30 graphs | 53488 aggregated | 18128 members | 550 scenarios x graph x q rows | 1000 matches | 10 nominal packages | 142 historical checks | 30 direct checks')
