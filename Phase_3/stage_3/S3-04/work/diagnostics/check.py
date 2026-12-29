"""Post-freeze evaluation checks. No dependence on the nominal implementation."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import json,hashlib,time,sys
from pathlib import Path
import numpy as np,pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.special import ndtri
import psutil,threadpoolctl

A=Path(__file__).resolve().parent
D=A.parent
P=D.parents[2]
out=A
if len(sys.argv)>1:
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    out=A/sys.argv[1]
    out.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):pd.DataFrame(obj).to_csv(out/(name+'.csv'),mode='x',index=False,encoding='utf-8-sig',float_format='%.17g')
def read(key):return pd.read_csv(D/(key+'.csv'),float_precision='round_trip')
def write(name,obj):
    with (out/name).open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,ensure_ascii=False)
def pools():
    threadpoolctl.threadpool_info()
    snap=threadpoolctl.threadpool_info()
    assert all(i['num_threads']==1 for i in snap)
    return snap
start=time.perf_counter()
before=pools()
sub=json.loads((D/'submission.json').read_text('utf8'))
assert all(sha(D/k)==v for k,v in sub['files'].items())
write('inputs.json',dict(submission=sha(D/'submission.json'),verified=list(sub['files']),
      plan=sha(A/'plan.md'),code=sha(A/'check.py'),threads=before))
m=read('members')
e=read('envelope')
f=read('matched')
access=read('access')
cases={25:[472,474],32:[2840],33:[3106],26:[222,426]}
labels=['C06','WX','WY','AY','AX']
DSTAR=ndtri(.95)+ndtri(.8)
zero=[]
ledger=[]
# Unique global DOF assembly, axial truss in SI. Direction retained for plotted loads.
for g,ids in cases.items():
    src=f'stage_1/T03-A/registry/{g}.npz'
    dig=sha(P/src)
    assert access[access.path==src].sha256.item()==dig
    keys='xyz_m connectivity E_Pa area_m2 member_role free force'.split()
    ledger.append(dict(g=g,path=src,sha256=dig,fields=' '.join(keys)))
    with np.load(P/src,allow_pickle=False) as x:
        X,bar,E,area,role,free,force=[x[k] for k in keys]
    dv=X[bar[:,1]]-X[bar[:,0]]
    L=np.sqrt((dv*dv).sum(axis=1))
    B=np.concatenate((-dv,dv),axis=1)/L[:,None]
    ind=(bar[:,:,None]*3+np.arange(3)).reshape(-1,6)
    kel=np.einsum('n,ni,nj->nij',E*area/L,B,B)
    r,c=np.broadcast_arrays(ind[:,:,None],ind[:,None,:])
    F=np.zeros((X.size,5))
    F[:,:2]=force.reshape(2,-1).T
    top=np.unique(bar[role=='upper_chord'])
    F[top*3+1,2]=1.
    for j,ax in [(3,1),(4,0)]:
        node=top[X[top,ax]>=(X[:,ax].min()+X[:,ax].max())/2]
        F[node*3+2,j]=-1.
    F=F[free]
    F[:,2:]*=np.linalg.norm(F[:,1])/np.linalg.norm(F[:,2:],axis=0)
    def solve(el):
        K=sp.coo_matrix((el.ravel(),(r.ravel(),c.ravel())),shape=(X.size,X.size)).tocsr()[free,:][:,free].tocsc()
        return splu(K,permc_spec='MMD_AT_PLUS_A').solve(F)
    u0=solve(kel)
    for j in ids:
        k2=kel.copy()
        k2[j-1]*=.9
        delta=1e6*(solve(k2)-u0)
        R=np.linalg.norm(delta,axis=0)
        z=np.sqrt((delta[free%3==2]**2).mean(axis=0))
        a=m[(m.g==g)&(m.member1==j)].iloc[0]
        score=np.linalg.norm(R[:2])/(1.25*np.sqrt(2))
        for col,name in enumerate(labels):
            zero.append(dict(g=g,member1=j,load=name,R_um=R[col],Zrms_um=z[col],D=score,
                 err_R_um=abs(R[col]-a['R_'+name+'_um']),err_Z_um=abs(z[col]-a['Zrms_'+name+'_um']),
                 err_D=abs(score-a.D)))
save('access',ledger)
zero=pd.DataFrame(zero)
zero['ok']=zero[['err_R_um','err_Z_um','err_D']].max(axis=1)<=1e-5
save('direct',zero)
save('failures',zero[~zero.ok])

feats=['length_m','area_m2','angle_deg','near_support_m']
rows=[]
rates=[]
picked=[]
for g,h in m.groupby('g'):
    assert np.array_equal(h.low,h.D<DSTAR)
    # Re-index using geometry only. Check selected controls and exact tie counts first.
    x=h[feats].to_numpy()
    sd=np.std(x,axis=0)
    sd[np.ptp(x,axis=0)==0]=0
    for name,subset in [('inner_web',h[(h.role=='web')&~h.end_x]),('lower_chord',h[h.role=='lower_chord'])]:
        idx=subset.member0.values
        for a in f[(f.g==g)&(f.control==name)].itertuples():
            dist=np.divide(x[a.end_member0]-x[idx],sd,out=np.zeros_like(x[idx]),where=sd>0)
            d2=np.sum(dist*dist,axis=1)
            assert idx[np.argmin(d2)]==a.control_member0 and np.sum(d2==d2.min())==a.ties
            for kind,mask in [('exact',d2==d2.min()),('tol1e-10',np.sqrt(d2)<=np.sqrt(d2.min())+1e-10)]:
                weak=subset.low.values[mask]
                rows.append(dict(g=g,end_member1=a.end_member1,control=name,mode=kind,n_options=int(mask.sum()),
                          supported=int(a.supported),anchor_low=int(a.end_low),chosen=int(a.control_low),
                          min_low=int(weak.min()),mean_low=weak.mean(),max_low=int(weak.max())))
    for case in ['S5','drop2','max5','equalF']+labels:
        score=h[case+'_um'].values
        line=e[(e.scenario==case)&(e.q==75)&(e.g==g)].iloc[0]
        old=h.low&(h.U_m_per_N>=np.percentile(h.U_m_per_N,75))
        new=h.low&(score>=np.percentile(score,75))
        assert np.array_equal(old,h.blind_U) and np.array_equal(new,h['blind_'+case])
        assert (sum(old&new),sum(old&~new),sum(new&~old))==(line.stay,line.leave,line.enter)
        for group,mask in [('all',np.ones(len(h),bool)),('end_web',h.end_x&(h.role=='web')),
                           ('inner_web',~h.end_x&(h.role=='web')),('upper_chord',h.role=='upper_chord'),
                           ('lower_chord',h.role=='lower_chord')]:
            n=int(sum(mask))
            rates.append(dict(g=g,scenario=case,group=group,n=n,n_low=sum(h.low&mask),rate_low=sum(h.low&mask)/n,
                         old=sum(old&mask),new=sum(new&mask),stay=sum(old&new&mask),enter=sum(~old&new&mask),
                         leave=sum(old&~new&mask),new_rate=sum(new&mask)/n))
        for a in h[new].itertuples():
            picked.append(dict(g=g,member1=a.member1,scenario=case,role=a.role,end_x=a.end_x,D=a.D,
               old=a.blind_U,score_um=getattr(a,case+'_um'),cut_um=line.cut_S_um,
               rank=getattr(a,'rank_'+case),Zrms_um=getattr(a,'Zrms_'+case+'_um',None)))
save('ties',rows)
t=pd.DataFrame(rows)
agg=['supported','anchor_low','chosen','min_low','mean_low','max_low']
save('tie_bounds',pd.concat([t,t.assign(g='ALL')]).groupby(['control','mode','g'])[agg].sum().reset_index())
rates=pd.DataFrame(rates)
save('by_class',rates)
save('equal_graph',rates.groupby(['scenario','group'])[['rate_low','new_rate']].mean().reset_index())
save('high_response',pd.DataFrame(picked).sort_values(['scenario','g','score_um'],ascending=[True,True,False]))
after=pools()
assert before==after
write('receipt.json',dict(seconds=time.perf_counter()-start,threads=after,
        peak_MiB=psutil.Process().memory_info().peak_wset/2**20,failed=int((~zero.ok).sum()),
        files={p.name:sha(p) for p in [*out.glob('*.csv'),out/'inputs.json']}))
print('direct maximum differences',zero[['err_R_um','err_Z_um','err_D']].max().to_dict())
print(t.groupby(['control','mode'])[agg].sum().to_string())
