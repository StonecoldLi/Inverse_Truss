"""Post hoc fixed family design. All mechanistic calculations use nominal quantities."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,hashlib,time,json,threadpoolctl,psutil,pandas as pd,numpy as np
from pathlib import Path as P
from scipy.special import ndtr
from scipy.optimize import brentq
R=P(__file__).resolve().parent;root=R.parents[3]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
checks={}
def track(f):checks[str(f.relative_to(root))]=sha(f);return f
def guard():
    np.eye(3)@np.eye(3)
    rr=threadpoolctl.threadpool_info();assert all(i['num_threads']==1 for i in rr);return rr
def bound(D,w,G):
    B=G*6*.05;D=np.maximum(D,1.e-9)
    def z(q):return .5*D+(q-np.log(w))/D
    q=brentq(lambda p:np.sum(ndtr(-z(p)))-B,-80.,40.)
    l=np.exp(q);Z=z(q)
    U=min(1.,l*B+np.maximum(w*ndtr(D-Z)-l*ndtr(-Z),0.).sum()+1.e-8)
    return U,l
def main():
    pilot='--pilot'in sys.argv
    start=time.perf_counter();b=guard();track(R/'compute.py');track(R/'plan.md')
    q=pd.read_csv(track(root/'stage_1/Stage1_Framework/split.csv'))
    if pilot:q=q.iloc[:1]
    designs=['z_55','xyz_35','z_all','site_all','xyz_all']
    arrs=[];audit=[]
    for g,fam in zip(q.g,q.family):
        with np.load(track(root/f'stage_1/T03-A/registry/{g}.npz'))as x:
            free=x['free'];role=x['member_role'];rho=x['rho'];forces=x['N']
        with np.load(track(root/'stage_2/S2-03/work/artifacts'/('pilot'if g in (35,44,53)else'design')/f'g{g}/operator.npz'))as y:
            J=y['G'];idx=y['100_z']
            assert np.allclose(forces,y['N']) and np.array_equal(np.sort(idx),np.where(free%3==2)[0])
        m=len(role);n=len(idx);sel=free[idx,None]-np.arange(2,-1,-1);tri=np.searchsorted(free,sel)
        assert (free[tri]==sel).all()
        picks=[idx[:(n*55+99)//100],tri[:(n*35+99)//100].ravel(),idx,tri.ravel(),slice(None)]
        cls,cs,ct=np.unique(role,return_counts=True,return_inverse=True)
        Q=np.column_stack([np.sqrt(np.sum(J[:,c]**2,1)*np.sum(forces**2,1)/2)/.00125 for c in picks])
        for d in [.10,.25]:
            ds=Q*(d/(1.-rho*d))[:,None]
            arrs.append(pd.DataFrame(dict(g=g,family=fam,role=role,rod=np.arange(1,m+1),d=d,w=1./(6*ct[cs]),**{key:ds[:,j]for j,key in enumerate(designs)})))
            for a,tag in enumerate(designs):
                for k,cl in enumerate(cls):
                    z=ds[cs==k,a]
                    audit.append(dict(g=g,family=fam,role=cl,d=d,layout=tag,n=len(z),below1=(z<=1).sum(),below3=(z<=3).sum(),median=np.median(z)))
        if psutil.Process().memory_info().peak_wset>3*1024**3:raise MemoryError()
    raw=pd.concat(arrs,ignore_index=True)
    results=[]
    for key in designs:
        for fam in ['all']+list(q.family.unique()):
            a=raw[raw.family==fam] if fam!='all'else raw
            g=a.g.nunique();w=a.w.to_numpy()/g;D=a[key].to_numpy()
            assert abs(w.sum()-1)<1.e-11
            u,price=bound(D,w,g)
            results.append(dict(layout=key,family=fam,g=g,n=len(a),p1=w[D<=1].sum(),p3=w[D<=3].sum(),upper=u,price=price))
    st=pd.DataFrame(results);print(st.round(6).to_string(index=False))
    files={}
    if not pilot:
        ref=pd.read_csv(track(R.parent/'refine/overall.csv')).set_index('cfg')
        assert len(raw)==106976
        for key in designs[:2]:
            assert abs(float(st[(st.layout==key)&(st.family=='all')].upper.iloc[0])-ref.loc[key].cap)<1.e-11
        for f,a in [('upper.csv',st),('strata.csv',pd.DataFrame(audit))]:
            a.to_csv(R/f,index=False,float_format='%.15g');files[f]=sha(R/f)
        np.savez_compressed(R/'distances.npz',g=raw.g.values,d=raw.d.values,rod=raw.rod.values,w=raw.w.values,layouts=np.array(designs),D=raw[designs].values)
        files['distances.npz']=sha(R/'distances.npz')
    assert all(sha(root/k)==v for k,v in checks.items())
    (R/('pilot.json'if pilot else'meta.json')).write_text(json.dumps(dict(inputs=checks,outputs=files,before=b,after=guard(),python=sys.version,numpy=np.__version__,peak=psutil.Process().memory_info().peak_wset,wall=time.perf_counter()-start),indent=2),encoding='utf-8')
if __name__=='__main__':main()
