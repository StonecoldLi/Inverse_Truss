"""CPU cost of repeated, independent, prescribed scalar static perturbations (see timing_protocol.md)."""
from mapdl_check import *
import platform, scipy, winreg
import importlib.util
if not importlib.util.find_spec("threadpoolctl"):sys.path.append("D:/anaconda/Lib/site-packages")
from threadpoolctl import threadpool_info,threadpool_limits
from time import perf_counter_ns
from statistics import median
def info():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        name=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    libraries=[{k:l.get(k) for k in ['user_api','internal_api','num_threads','version','architecture']} for l in threadpool_info()]
    assert all(l['num_threads']==1 for l in libraries)
    return dict(processor=name,platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,libraries=libraries,protocol_sha=sha(OUT/'timing_protocol.md'),script_sha=sha(Path(__file__)))
def run_one(t):
    x=dev.inputs(t)
    L,B=geom(x);f=x['free'];c=x['fixed'];Bf=B[:,f];Bft=Bf.T;Bt=B.T;BcT=B[:,c].T
    F=np.column_stack([getF(x,'C06'), getF(x,'WX')])
    k=x['E_Pa']*x['area_m2']/L
    rods=[]
    for j in '123':
        s=dev.items[t]['states']['G'+j]
        i,=np.flatnonzero(x['member_ids']==s['members'][0])
        q=np.zeros_like(F)
        q[3*x['connectivity'][i]+2,0]=x['density_kg_m3'][i]*9.81*L[i]*x['area_m2'][i]/2
        rods.append((i,s['d'],q))
    def decompose(z):
        K=(Bft@Bf.multiply(z[:,None])).tocsc()
        return splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
    def restore(u,z,P):
        N=z[:,None]*(Bf@u)
        return (u,N,BcT@N-P[c])
    def base():
        decomposition=decompose(k)
        return decomposition,decomposition.solve(F[f])
    ready=base()
    def full():
        out=[]
        for i,d,q in scenarios:
            z=k.copy();z[i]*=1-d
            P=F+d*q
            u=decompose(z).solve(P[f])
            out.append(restore(u,z,P))
        return out
    def rank(pre):
        factor,H=ready if pre else base()
        vectors={};out=[]
        for i,_,q in rods:
            b=Bf[i,:].toarray().ravel()
            V=factor.solve(np.column_stack((b,q[f,0])))
            vectors[i]=b,V[:,0],V[:,1],float(k[i]*(b@V[:,0]))
        for i,d,q in scenarios:
            z=k.copy();z[i]*=1-d
            P=F+d*q
            b,v,h,rho=vectors[i]
            # K0^{-1}F(d) with gravity correction only for C06.
            u=H.copy()
            u[:,0]+=d*h
            assert 1-d*rho>1e-8
            u+=v[:,None]*((d*k[i]/(1-d*rho))*(b@u))[None,:]
            out.append(restore(u,z,P))
        return out
    def check(out,ref):
        e=np.zeros(4)
        for (i,d,q),sol,ans in zip(scenarios,out,ref,strict=True):
            P=F+d*q
            for j in range(2):
                for n0 in range(3):e[n0]=max(e[n0],rel(sol[n0][:,j],ans[n0][:,j]))
                e[3]=max(e[3],rel(Bft@sol[1][:,j],P[f,j]))
        assert np.isfinite(e).all() and max(e)<1e-7, (t,e)
        return e
    methods=[('refactor',full),('rank_setup',lambda:rank(False)),('rank_reuse',lambda:rank(True))]
    records=[]
    for multi in (False,True):
        scenarios=[(i,d,q) for i,dt,q in rods for d in ((.05,.10,.20,.40) if multi else (dt,))]
        size=len(scenarios); ref=full()
        for name,fn in methods:check(fn(),ref)
        for r in range(9):
            case=r%3
            for order,(name,fn) in enumerate(methods[case:]+methods[:case]):
                t0=perf_counter_ns();result=fn();elapsed=(perf_counter_ns()-t0)*1e-6
                u,N,R,balance=check(result,ref)
                records.append(dict(tag=t,n_bars=len(k),n_states=size,n_rhs=2*size,method=name,rep=r+1,order=order+1,
                                  ms=elapsed,u_err=u,N_err=N,R_err=R,eq_err=balance))
                del result
    return records
if __name__=='__main__':
    with threadpool_limits(limits=1):
        env=info()
        print(env['processor'],flush=True);data=[]
        for t in selected:
            data+=run_one(t);print(t,len(data),flush=True)
        assert len(data)==486
        pp=OUT/'costs';pp.mkdir(exist_ok=True)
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
