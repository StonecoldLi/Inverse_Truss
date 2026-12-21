"""Second timing, same settings and kernel. Check actual OpenBLAS counts through its native API."""
from timing import *
import psutil, ctypes
def audit_native():
    rec=[]
    names=('scipy_openblas_get_num_threads','scipy_openblas_get_num_threads64_','scipy_openblas_get_num_threads_64_','openblas_get_num_threads64_','openblas_get_num_threads')
    for a in psutil.Process().memory_maps():
        if 'openblas' not in a.path.lower() or not a.path.lower().endswith('.dll'):continue
        op=ctypes.CDLL(a.path)
        seen={name:getattr(op,name)() for name in names if hasattr(op,name)}
        assert seen and all(v==1 for v in seen.values())
        rec.append(dict(module=Path(a.path).name,num_threads=1,functions=seen))
    assert len(rec)>=2 and any('64_' in a['module'] for a in rec)
    return rec
if __name__=='__main__':
    with threadpool_limits(limits=1):
        env=info()
        env['legacy_detector']=env.pop('libraries');env['libraries']=audit_native()
        env['verification_script_sha']=sha(Path(__file__));env['threads']={}
        print(env['processor'],flush=True);data=[]
        for t in selected:
            before=audit_native()
            data+=run_one(t)
            env['threads'][t]={'before':before,'after':audit_native()}
            print(t,len(data),flush=True)
        assert len(data)==486
        pp=OUT/'costs_verified';pp.mkdir(exist_ok=True)
        dump(pp/'environment.json',env)
        writecsv(pp/'per_request.csv',data)
        pairs=[];summary=[]
        for n in [3,12]:
            for tag in selected:
                s=[r for r in data if r['tag']==tag and r['n_states']==n]
                line=dict(tag=tag,n_states=n,n_bars=s[0]['n_bars'])
                for key in ['refactor','rank_setup','rank_reuse']:
                    a=[r for r in s if r['method']==key]
                    assert len(a)==9 and all(sum(r['order']==j for r in a)==3 for j in [1,2,3])
                    line[key]=median([r['ms'] for r in a])
                for key in ['rank_setup','rank_reuse']:
                    line['ratio_'+key]=line['refactor']/line[key]
                pairs.append(line)
            these=[r for r in pairs if r['n_states']==n]
            for key in ['refactor','rank_setup','rank_reuse','ratio_rank_setup','ratio_rank_reuse']:
                a=[r[key] for r in these]
                low,m,high=np.quantile(a,[.25,.5,.75])
                count=sum(v>1 for v in a) if key.startswith('ratio_') else ''
                summary.append(dict(n_states=n,measure=key,q25=low,median=m,q75=high,refactor_slower=count))
                print(n,key,round(m,4),count,flush=True)
        print('maximum errors', [max(r[z] for r in data) for z in ['u_err','N_err','R_err','eq_err']])
        writecsv(pp/'by_structure.csv',pairs);writecsv(pp/'summary.csv',summary)
