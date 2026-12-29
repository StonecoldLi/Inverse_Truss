"""Carry across-date 4/16-window estimates into a paired inverse/forward calculation.
A deliberately optimistic localization oracle fixes the correct member.
Conditional probe, not a new field observation or estimate of initial curvature.
"""
from equivalence import *
from windows import s0,X,S
def measured():
    obs=read(R/'window_ordinates.csv');inj=read(R/'window_trials.csv')
    cuts={q['rule']:float(q['tau'])for q in read(R/'window_summary.csv')}
    masks={'mid':[0,7,8,15],'optimum':[0,5,10,15],'all':list(range(16))}
    def vec(q):return np.array([float(q['z'+str(i+1)])for i in range(16)])
    Z={(q['epoch'],int(q['edge'])):vec(q)for q in obs}
    vals={}
    for name,idx in masks.items():
        M=np.linalg.pinv(np.c_[X[idx],S[idx]])[2:]
        vals[name]={('blank',j,0,0):M@(w-Z['22',j])[idx] for (t,j),w in Z.items() if t=='24'}
        for q in inj:
            if q['rule']!=name:continue
            vals[name][q['kind'],int(q['edge']),int(q['den']),int(q['sign'])]=np.array([float(q['d1']),float(q['d2'])])
    return vals,cuts
def conditions(z,den,case,vals,cuts):
    keys=[];a=[];desc=[]
    for j,eid in enumerate(z['edges']):
        for mode in [1,2]:
            for sign in [-1,1]:
                key=('B'+str(mode),eid,den,sign) if case!='Mstar'else ('blank',eid,0,0)
                keys.append(j);a.append(np.eye(2)[mode-1]*z['L'][j]*sign/den)
                desc.append(dict(edge=eid,mode=mode,sign=sign,kind=key[0]))
    idx=np.array(keys);a=np.array(a)
    d=np.full(len(idx),.15 if case=='BM' else 0.)
    if case=='Mstar':
        b=cshape(a);d=b/(1.+b);a=a*0.
    est={'straight':a*0.,'oracle':a}
    for rule in ['mid','optimum','all']:
        A1=np.stack([vals[rule][q['kind'],q['edge'],den if q['kind']!='blank'else 0,q['sign'] if q['kind']!='blank'else 0] for q in desc])
        gate=np.linalg.norm(A1,axis=1)>cuts[rule]
        est[rule]=A1*gate[:,None]
        if rule=='all':
            est['all_raw']=A1
            est['first_only']=A1*np.column_stack([abs(A1[:,0])>cuts[rule],np.zeros(len(A1))])
    return desc,idx,d,a,est
def run():
    vals,cuts=measured()
    rows=[];det=[]
    for soft in [0,1]:
        z=model(soft)
        for den in [1000,3000]:
            for case in ['B','Mstar','BM']:
                desc,j,d,a,est=conditions(z,den,case,vals,cuts)
                l=z['L'][j];rho=z['rho'][j];n=z['N'][j];t=z['T'][:,j].T
                x,_,_=rod(l,a,d,n,rho,True)
                tnorm=np.linalg.norm(t,axis=1);m1=tnorm/np.sqrt(t.shape[1])*1e6
                m2=np.sqrt((z['Fshape'][:,j]**2).mean(0))
                for sd,reps in [(0.,1),(1.25,256)]:
                    noise=np.random.default_rng([20261227,619,soft,den]).standard_normal((len(j),reps,2))
                    y=x[:,None,:2]+(sd*1.e-6*np.sqrt(2)/tnorm)[:,None,None]*noise
                    for name,p in est.items():
                        dh=identify(l[:,None],p[:,None,:],y,n[:,None,:2],rho[:,None])
                        if name=='oracle' and sd==0:assert abs(dh[:,0]-d).max()<1.e-9
                        dx,_,_=rod(l[:,None],p[:,None,:],dh,n[:,None,2:],rho[:,None],True)
                        err=abs(x[:,None,2]-dx[:,:,0]);u=m1[:,None]*err
                        u0=m1[:,None]*abs(x[:,None,2]);nf=m2[:,None]*err
                        de=dh-d[:,None];ae=abs(de)
                        rows.append(dict(soft=soft,den=den,case=case,single_um=sd,rule=name,patterns=len(j),reps=reps,
                            estimates=dh.size,shape_used=np.count_nonzero(np.linalg.norm(p,axis=-1)),d_true=d.mean(),d_bias=de.mean(),d_med_abs=np.median(ae),d_MAE=ae.mean(),
                            d_p90_abs=np.percentile(ae,90),U0_um=u0.mean(),U_um=u.mean(),U_p90_um=np.percentile(u,90),N_N=nf.mean(),worse=(u>u0+1e-9).sum(),at_ceiling=(dh>=.25).sum()))
                        for i,q in enumerate(desc):
                            det.append(dict(soft=soft,den=den,case=case,single_um=sd,rule=name,**q,d=d[i],a1=a[i,0],a2=a[i,1],est1=p[i,0],est2=p[i,1],reps=reps,
                                mean_d=dh[i].mean(),d_MAE=ae[i].mean(),U0_um=u0[i,0],U_um=u[i].mean(),worse=(u[i]>u0[i]+1e-9).sum(),N_N=nf[i].mean()))
                print('done',soft,den,case,flush=True)
    save('fusion_rows.csv',det);save('fusion_summary.csv',rows)
    for v in rows:
        if v['soft']==0 and v['den']==1000 and v['rule'] in ['straight','optimum','all','oracle']:
            print(v['case'],v['single_um'],v['rule'],*[round(v[k],8)for k in ['d_MAE','U0_um','U_um','worse']])
if __name__=='__main__':run()
