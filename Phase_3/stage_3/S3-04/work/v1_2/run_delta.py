"""Read-only upstream. Execution checks for K3-04. Use a fresh subdirectory on replay."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,time,datetime,hashlib,platform,traceback
from pathlib import Path
import numpy as np,pandas as pd,psutil,threadpoolctl
import check_a, check_b, check_cd, evidence

A=Path(__file__).resolve().parent
D=A.parent
P=D.parents[2]
K=D.parent/'key'
R=D.parent/'review'
T=P/'stage_3'
V=T/'前期思考/ver_2'
W=D/'v1_1'
ORDER=[25,32,33,26,27,28,29,30,31,34]
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(i) for i in x]
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,np.generic):return x.item()
    return x
def write(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(plain(obj),f,indent=2,ensure_ascii=False,allow_nan=False)
def df(p):return pd.read_csv(p,float_precision='round_trip')
def save(p,x):pd.DataFrame(x).to_csv(p,index=False,mode='x',encoding='utf-8-sig',float_format='%.17g')
def pools():
    np.ones((16,16))@np.eye(16)
    threadpoolctl.threadpool_info()
    return threadpoolctl.threadpool_info()
def digest(pred):
    h=hashlib.sha256()
    for g in ORDER:
        for key,y in sorted(pred[g].items()):
            h.update(f'{g}/{key}'.encode())
            h.update(y.tobytes())
    return h.hexdigest()
def run(out,access,issues):
    frozen={D/'delivery.json':'7f8bfc511483e32532cf85c1bd4374e5c2a92a0dd1a01dd7396d20735456bf6a',
        W/'delivery.json':'ef6e1e624b64ad0a3c3b3056823eb7a55270cc1332d6e2a4bf4b3fccaf71fc9e',
        K/'decision.md':'b65ab816e315b9a899a29f874f68a4cc37588288b6eedeb38509d2aa85fafbfa',
        T/'astra_phase3_stage3_todo_v1.0_20261225.md':'9cf827c80260e5d03a27ca73fd4edcff6a7eccd574a3d56f855df1b067fe640a'}
    def version(p,phase,fields):
        val=sha(p)
        access.append(dict(time=now(),phase=phase,path=p.relative_to(P).as_posix(),
                           fields=fields,sha256=val,status='version' if p not in frozen else ('ok' if val==frozen[p] else 'failed')))
        if p in frozen and frozen[p]!=val:raise ValueError('digest mismatch '+str(p))
        return p
    for root in [D,W]:
        manifest=read(version(root/'delivery.json','scope','files'))
        for file,s in manifest['files'].items():frozen[root/file]=s
    for p in [T/'astra_phase3_stage3_todo_v1.0_20261225.md',K/'decision.md',T/'S3-01/key/decision.md',
              R/'review.md',R/'independent_audit.py',D/'plan.md',W/'plan.md',D/'diagnostics/check.py',
              D/'physics.py',V/'大纲与ver1综合审查及创新研究方案.md',V/'verification_experiments.py']:
        version(p,'scope','protocol, coverage and cited lines only')
    reg=df(version(D/'access.csv','scope','nominal hashes'))
    for row in reg[reg.stage=='nominal'].itertuples():
        if row.g in ORDER:frozen[P/row.path]=row.sha256
    files=['plan.md','run_delta.py','check_a.py','check_b.py','check_cd.py','evidence.py']
    write(out/'preregister.json',dict(time=now(),order=ORDER,sources=access,code={f:sha(A/f) for f in files}))
    lib0,lib1=[read(version(root/'library.json','nominal','index, file paths, budgets, candidate limits')) for root in [D,W]]
    old={row['g']:row for row in lib0['graphs']}
    new={row['g']:row for row in lib1['graphs']}
    assert set(old)==set(new)==set(ORDER)
    data={};pred={};wx={};timing=[]
    for g in ORDER:
        t=time.perf_counter()
        design=D/f'design/G{g}.npz'
        assert (D/old[g]['file']).resolve()==design==(W/new[g]['file']).resolve()
        assert frozen[design]==old[g]['sha256']==new[g]['sha256']
        with np.load(version(design,'nominal','all nominal arrays'),allow_pickle=False) as z:
            data[g]={k:z[k] for k in z.files}
        x=data[g]
        assert list(x['load_id'])==['C06','WX','WY','AY','skew30','skew45','skew60']
        op=P/f'stage_2/S2-03/work/artifacts/design/g{g}/operator.npz'
        with np.load(version(op,'nominal','G only'),allow_pickle=False) as z:G=z['G']
        pred[g]=check_b.predict(x,G)
        if g==26:G26=G
        del G
        tr=P/f'stage_1/T03-A/registry/{g}.npz'
        with np.load(version(tr,'nominal','force[1] WX only'),allow_pickle=False) as z:wx[g]=z['force'][1].copy()
        timing.append(dict(g=g,n=len(x['conn0']),seconds=time.perf_counter()-t))
    first=digest(pred)
    write(out/'submission.json',dict(time=now(),nominal=first,plan_sha256=sha(out/'preregister.json'),
        source_hashes={r['path']:r['sha256'] for r in access if r['phase']=='nominal'},timing=timing))
    def tab(p):return df(version(p,'evaluation','frozen table'))
    m=tab(D/'members.csv')
    st=tab(W/'stability.csv')
    res={}
    def branch(name,fn):
        try:
            result,bad=fn()
            for r in bad:issues.append(dict(branch=name,key=str(r.get('key','')),detail=json.dumps(plain(r),ensure_ascii=False)))
            res[name]=result
        except Exception as exc:
            issues.append(dict(branch=name,key='exception',detail=repr(exc)))
            traceback.print_exc()
    def ranking():
        probe,summary=evidence.g33(m[m.g==33],pred[33])
        save(out/'g33_rank.csv',probe)
        ref=tab(V/'cylindrical_load_envelope_audit.csv')
        row=ref[ref.g==33].iloc[0]
        assert (row.m_members,row.ver1_unweighted_blind,row.ver1_in_service_env_q75)==(summary['n'],summary['n_subset'],summary['S5_high'])
        assert summary['median_member1']==1576 and summary['median_rank']==1279 and summary['WY_high']==9
        assert len(probe)==9 and (probe.equal_including_self==1).all()
        return summary,[]
    def coverage():
        cv,extra,lookup=evidence.audit(m,tab(D/'envelope.csv'),tab(D/'migration.csv'),
                                    tab(D/'loads.csv'),tab(D/'diagnostics/high_response.csv'),ORDER)
        save(out/'coverage.csv',cv)
        save(out/'export_index.csv',lookup)
        save(out/'high_response_max3.csv',extra)
        issues=[]
        for r in cv.itertuples():
            if r.graph_mismatches+r.total_mismatches:
                issues.append(dict(key=(r.scenario,r.q),graph=r.graph_mismatches,total=r.total_mismatches))
        assert len(extra)==44 and extra.old.sum()==36
        return dict(by_graph_cells=cv.graph_cells.sum(),total_cells=cv.total_cells.sum(),
            by_graph_max=cv.graph_max_abs.max(),total_max=cv.total_max_abs.max(),
            additional_max3=len(extra),max3_stay=extra.old.sum()),issues
    def contrast():
        c,ratios=evidence.cross(m)
        stable=st[(st.score=='drop2')&(st.n_rules==3)].merge(m[['g','member1','blind_U']],
              on=['g','member1'],how='left',validate='1:1')
        assert len(stable)==43 and stable.blind_U.sum()==33 and stable.blind_U.notna().all()
        d=stable.groupby('g').agg(n=('member1','size'),from_99=('blind_U','sum'),
                 mirror_groups=('end_web_group1','nunique')).reindex(ORDER,fill_value=0)
        d['outside_99']=d.n-d.from_99
        save(out/'stable_origins.csv',d.reset_index())
        return dict(cross_counts=c,energy_shares=ratios,stable43=d.sum().to_dict()),[]
    branch('G33',ranking)
    branch('coverage',coverage)
    branch('denominators',contrast)
    branch('A',lambda:check_a.run(m,tab(D/'matched.csv'),tab(W/'matching.csv')))
    branch('B',lambda:check_b.run(pred,m,tab(W/'mid_by_graph.csv'),tab(W/'mid_hits.csv'),st))
    branch('CD',lambda:check_cd.run(data,G26,wx,m,tab(W/'mirror_groups.csv'),tab(W/'twins.csv'),
        tab(W/'mirror_field.csv'),tab(W/'load_scale.csv'),tab(W/'wx_components.csv'),lib0,lib1))
    assert first==digest(pred)
    write(out/'checks.json',res)

def main():
    assert __debug__
    out=A
    if len(sys.argv)>1:
        assert len(sys.argv)==2 and sys.argv[1].isidentifier()
        out=A/sys.argv[1]
        out.mkdir()
    if (out/'access.csv').exists():raise FileExistsError('Use a new output name')
    t=time.perf_counter()
    before=pools()
    access=[];issues=[]
    try:run(out,access,issues)
    except Exception as exc:
        issues.append(dict(branch='inputs',key='exception',detail=repr(exc)))
        raise
    finally:
        after=pools()
        if before!=after or any(a['num_threads']!=1 for a in after):
            issues.append(dict(branch='threads',key='pools',detail='check resources'))
        save(out/'access.csv',access)
        save(out/'exceptions.csv',pd.DataFrame(issues,columns=['branch','key','detail']))
        write(out/'resource.json',dict(time=now(),cpu=platform.processor(),python=sys.version,
            numpy=np.__version__,pandas=pd.__version__,before=before,after=after,seconds=time.perf_counter()-t,
            peak_MiB=psutil.Process().memory_info().peak_wset/2**20,failures=len(issues)))
    print('checks',list(read(out/'checks.json')),'issues',len(issues))
    if issues:print(issues[:2]);sys.exit(1)
if __name__=='__main__':main()
