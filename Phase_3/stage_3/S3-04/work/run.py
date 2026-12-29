"""python -B -X utf8 run.py --build  OR  --replay NAME. Never writes upstream."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
import argparse,datetime,hashlib,json,platform,sys,time,traceback
from pathlib import Path
import numpy as np
import scipy,psutil,threadpoolctl
import pandas as pd
import physics as ph
import pairing,candidates,rotation

D=Path(__file__).resolve().parent
P=D.parents[2]
T=P/'stage_3'
C=P/'stage_2/S2-06/work/continuous'
U=T/'前期思考/ver_1'
W=T/'前期思考/ver_2'
TODO=T/'astra_phase3_stage3_todo_v1.0_20261225.md'
ORDER=[25,32,33,*range(26,32),34,*range(35,55)]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat()
def write(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def save(out,name,obj):
    pd.DataFrame(obj).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',mode='x',float_format='%.17g')
def pools():
    np.eye(3)@np.ones(3)
    b=threadpoolctl.threadpool_info()
    assert all(p['num_threads']==1 for p in b)
    return b
def peak():return getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)/2**20

class Log:
    def __init__(self,out):
        self.out=out
        self.access=[]
        self.fail=[]
    def read(self,p,fields,stage,g='',expected=None):
        dig=sha(p)
        self.access.append(dict(time=now(),stage=stage,g=g,path=p.relative_to(P).as_posix(),
                            fields=fields,sha256=dig,check='versioned' if expected is None else ('ok' if dig==expected else 'mismatch')))
        if expected is not None and dig!=expected:raise ValueError(f'Input digest mismatch {p}')
        return p
    def bad(self,g,stage,n,exc):
        self.fail.append(dict(g=g,stage=stage,n_expected=n,error=repr(exc),time=now()))
        print(g,stage,repr(exc),flush=True)
    def close(self):
        save(self.out,'access',self.access)
        save(self.out,'failures',pd.DataFrame(self.fail,columns=['g','stage','n_expected','error','time']))

def inputs(g,ref,log):
    def get(p,keys):
        name=str(p.relative_to(P)).replace('/','\\')
        with np.load(log.read(p,','.join(keys),'nominal',g,ref[name]),allow_pickle=False) as a:
            return {k:a[k] for k in keys}
    keys=ph.KEYS if g<35 else 'free fixed xyz_m E_Pa area_m2 length_m rho member_role force N'.split()
    x=get(P/f'stage_1/T03-A/registry/{g}.npz',keys)
    folder='pilot' if g in (35,44,53) else 'design'
    y=get(P/f'stage_2/S2-03/work/artifacts/{folder}/g{g}/operator.npz',['G','100_z'])
    return x,y['G'].T*.001,y['100_z']

def run(out,log):
    t0=time.perf_counter()
    scipy.sparse.linalg.splu(scipy.sparse.eye(3,format='csc')).solve(np.ones(3))
    before=pools()
    code=['plan.md','physics.py','candidates.py','rotation.py','pairing.py','run.py','compare.py']
    write(out/'preregister.json',dict(time=now(),order=ORDER,dstar=ph.STAR,
          code={name:sha(D/name) for name in code},version='S3-04 v1.0',threads=before))
    roster=T/'S3-01/work/split.csv'
    for path,scope in [(TODO,'§3,4,S3-04,05 interface'),(T/'S3-01/work/protocol.md','47,58'),
              (T/'S3-01/work/evaluation/streams.csv','S3-04 aux only'),
              *[(T/f'S3-0{i}/key/decision.md','04 dependencies') for i in (1,2,3)],
              (C.parent/'family/README.md','family protocol'),(C.parent/'family/compute.py','L30-42'),
              (C/'simulate.py','L31-38'), (W/'verification_experiments.py','source L123-229'),
              (U/'网架损伤反演_文献对照与创新建议.md','L28-57 existing claims'),(U/'idea.md','L195-248')]:
        log.read(path,scope,'plan_source_digest')
    meta=pd.read_csv(log.read(roster,'g,family,members,free_z,p_Z55,p_XYZ35,exposure','group')).set_index('g')
    assert set(meta.index)==set(ORDER)
    ref=json.loads(log.read(C/'simulation.json','inputs nominal digests','group').read_text(encoding='utf8'))['inputs']
    full,counts,env,lib,nodes,checks,graphs,loadbook=[],[],[],[],[],[],[],[]
    for i,g in enumerate(ORDER):
        start=time.perf_counter()
        info=meta.loc[g]
        n=int(info.members)
        stage='first3' if i<3 else 'cylinder' if g<35 else 'summary_only'
        rec={'g':g,'order':i+1,'stage':stage,'n_expected':n,'time':now(),'ok':False}
        try:
            x,V,z=inputs(g,ref,log)
            a,b=ph.masks(x,z)
            F=candidates.loads(x) if g<35 else x['force'].reshape(2,-1).T[x['free']]
            assert (V.shape[1],len(z),len(a),len(b)//3)==(n,info.free_z,info.p_Z55,info.p_XYZ35)
            m,N,diagnostics=ph.base(g,x,V,F,z,a,b)
            rec.update(diagnostics)
            if g<35:
                geom,nod=pairing.describe(g,x)
                m=pd.concat([m,geom],axis=1)
                check=rotation.audit(g,x,V,F,a,b)
                checks.extend(check)
                if not all(r['ok'] for r in check):
                    log.bad(g,'invariance_hold_for_review',n,ValueError('check invariance.csv'))
                nodes.append(nod)
                for j,name in enumerate(ph.LOADS):
                    loadbook.append(dict(g=g,load=name,fit=j<2,design=j!=4,nonzero=int(np.count_nonzero(F[:,j])),
                                         norm_N=np.linalg.norm(F[:,j]),weight5=1,weight_equalF=(np.linalg.norm(F[:,1])/np.linalg.norm(F[:,j]))**2))
                m,e=ph.scenarios(m,N,V,F,z)
                full.append(m)
                env.extend(e)
                lib.append(candidates.export(g,x,F,z,m.U_m_per_N.values,out))
            counts.extend(ph.counts(m,info.family,g in (35,45)))
            rec['ok']=True
            del V,x
        except Exception as exc:
            log.bad(g,stage,n,exc)
            traceback.print_exc()
        rec.update(seconds=time.perf_counter()-start,peak_MiB=peak())
        graphs.append(rec)
        print(stage,g,rec['ok'],round(rec['seconds'],2),flush=True)
        if i in (2,9):
            write(out/('first3.json' if i==2 else 'cylinders.json'),dict(time=now(),progress=graphs,holds=log.fail))
    save(out,'graphs',graphs)
    save(out,'invariance',checks)
    save(out,'counts',counts)
    num=pd.DataFrame(counts)
    grouping=['family','group']
    names=list(num.columns[4:])
    totals=pd.concat([num.groupby(grouping)[names].sum().reset_index(),
        num[num.group.isin(['all','web','upper_chord','lower_chord'])].assign(family='ALL').groupby(grouping)[names].sum().reset_index()])
    save(out,'totals',totals)
    if full:
        m=pd.concat(full,ignore_index=True).sort_values(['g','member0']).reset_index(drop=True)
        assert m.columns.is_unique and not m.duplicated(['g','member0']).any()
        p,s=pairing.match(m)
        save(out,'matched',p)
        save(out,'match_summary',s)
        save(out,'members',m)
        save(out,'nodes',pd.concat(nodes).sort_values(['g','node0']))
        save(out,'loads',loadbook)
        e=pd.DataFrame(env).sort_values(['g','scenario','q'])
        save(out,'envelope',e)
        save(out,'migration',e.groupby(['scenario','q'])[['n','low','high_U','high_S','high_both','old','new',
             'stay','leave','enter','neither','nonlow','new_end_web']].sum().reset_index())
        candidates.finish(lib,out)
    after=pools()
    write(out/'resource.json',dict(before=before,after=after,unchanged=before==after,
           cpu=platform.processor(),platform=platform.platform(),python=sys.version,numpy=np.__version__,
           scipy=scipy.__version__,pandas=pd.__version__,elapsed_s=time.perf_counter()-t0,peak_MiB=peak(),
           online='not applicable',time=now()))
    if before!=after:log.bad('all','threads',53488,ValueError('see resource.json'))
def main():
    parser=argparse.ArgumentParser()
    how=parser.add_mutually_exclusive_group(required=True)
    how.add_argument('--build',action='store_true')
    how.add_argument('--replay')
    args=parser.parse_args()
    out=D
    if args.replay:
        if not args.replay.isidentifier():raise ValueError('Use a new simple subdirectory name')
        out=D/args.replay
        out.mkdir()
    if (out/'preregister.json').exists():raise FileExistsError('Frozen. Use --replay NAME.')
    log=Log(out)
    try:run(out,log)
    except Exception as exc:
        log.bad('all','pipeline',53488,exc)
        raise
    finally:log.close()
    paths=[*out.glob('*.csv'),*out.glob('*.json'),*(out/'design').glob('*.npz')]
    write(out/'submission.json',dict(time=now(),files={p.relative_to(out).as_posix():sha(p) for p in paths}))
    print('frozen',len(paths),'files, holds',len(log.fail))
if __name__=='__main__':main()
