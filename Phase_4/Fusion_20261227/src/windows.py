"""Four axial windows after full-cloud tracing. No new field observations.
Design selected using normalized axial locations only. 16 choose 4 = 1820.
"""
from scan_injection import *
from itertools import combinations
s0=.125+.05*np.arange(16)
X=np.c_[np.ones(16),s0];S=np.c_[np.sin(np.pi*s0),np.sin(2*np.pi*s0)]
def design(idx):
    z=X[idx];M=S[idx]-z@np.linalg.lstsq(z,S[idx],rcond=None)[0]
    return np.linalg.svd(M,compute_uv=False)[-1]
def slices(pts,w):
    s,v,h=pts;z=h+w
    ix=np.floor(s*20).astype(int)-2;t=[]
    for k in range(16):
        ids=(ix==k)&(abs(z)<.2)
        q=z[ids]
        counts,b=np.histogram(q,bins=np.arange(-.2,.2021,.002))
        peak=b[gaussian_filter1d(counts.astype(float),1.7).argmax()]+.001
        good=abs(q-peak)<.012
        mat=np.c_[np.ones(len(q)),s[ids]-s0[k],v[ids]]
        for wid in [.012,.009,None]:
            if good.sum()<35:break
            par=np.linalg.lstsq(mat[good],q[good],rcond=None)[0]
            if wid is not None:good=abs(q-mat@par)<wid
        t.append(par[0] if good.sum()>=35 else np.nan)
    return np.array(t)
def run():
    masks=[list(q)for q in combinations(range(16),4)]
    scores=[design(ix)for ix in masks];best=masks[int(np.argmax(scores))]
    groups=dict(mid=[0,7,8,15],uniform=[0,5,10,15],optimum=best,all=list(range(16)))
    save('four_window_design.csv',[dict(windows='|'.join(str(j+1) for j in idx),position='|'.join(f'{s0[j]:.3f}'for j in idx),singular=val) for idx,val in zip(masks,scores)])
    print('best',best,s0[best],max(scores),flush=True)
    proj={name:np.linalg.pinv(np.c_[X[idx],S[idx]])[2:]for name,idx in groups.items()}
    def coeff(y):return {key:proj[key]@y[idx]for key,idx in groups.items()}
    raw={};v=[];sig=[];per_trial=[]
    length={int(q['edge']):float(q['L22']) for q in read(R/'chords.csv')}
    for tag in ['22','23','24']:
        for j,pts in samples(tag):
            s=pts[0];z=slices(pts,0)
            raw[tag,j]=coeff(z)
            sig.append(dict(epoch=tag,edge=j,**{f'z{k+1}':t for k,t in enumerate(z)}))
            if tag!='24':continue
            phi=np.sin(np.pi*s);psi=np.sin(2*np.pi*s)
            for typ,shape in [('B1',phi),('B2',psi),('mix',(phi+psi)/np.sqrt(2)),('local',np.sin(np.pi*np.clip(2*(s-.25),0.,1.)))]:
                for den in [1000,3000]:
                    for sign in [-1,1]:
                        amp=sign*length[j]/den;vals=slices(pts,amp*shape);out=coeff(vals)
                        per_trial.append(dict(edge=j,kind=typ,den=den,sign=sign,amp=amp,**{f'z{k+1}':t for k,t in enumerate(vals)}))
                        for key,p in out.items():
                            gap=p-raw['22',j][key];fixed=p-raw['24',j][key]
                            v.append(dict(rule=key,edge=j,kind=typ,den=den,sign=sign,amp=amp,d1=gap[0],d2=gap[1],mag=np.linalg.norm(gap),coef1=fixed[0]/amp,coef2=fixed[1]/amp))
        print('windows scanned',tag,flush=True)
    save('window_ordinates.csv',sig)
    save('window_injected_ordinates.csv',per_trial)
    summarize(raw,v,groups)
def summarize(raw,v,groups):
    stat=[]
    for key,ids in groups.items():
        diff=lambda t:np.array([np.linalg.norm(a[key]-raw['22',j][key]) for (tag,j),a in raw.items() if tag==t])
        train=diff('23');test=diff('24')
        tau=np.nanmax(train)
        for a in v:
            if a['rule']!=key:continue
            a['valid']=int(np.isfinite(a['mag']))
            a['detect']=int(a['mag']>tau)
            form='B1' if abs(a['d1'])>abs(a['d2'])else 'B2'
            correct=a['kind']==form and a[form.replace('B','d')]*a['sign']>0
            a['right']=int(a['detect'] and correct)if a['kind'] in ['B1','B2'] else None
        for den in [1000,3000]:
            for kind in ['B1','B2','mix','local']:
                t=[a for a in v if a['rule']==key and a['kind']==kind and a['den']==den]
                row=dict(rule=key,den=den,kind=kind,nwin=len(ids),s='|'.join(f'{s0[j]:.3f}'for j in ids),minimum=design(ids),tau=tau,ntrain=np.isfinite(train).sum(),ntest=np.isfinite(test).sum(),natural=(test>tau).sum(),n=len(t),valid=sum(a['valid']for a in t),alarm=sum(a['detect']for a in t),correct=sum(a['right']for a in t)if t[0]['right']is not None else None)
                stat.append(row)
                if kind in ['B1','B2']:print(key,den,kind,*[round(float(row[q]),5)for q in ['minimum','tau','ntrain','natural','valid','alarm','correct']])
    save('window_summary.csv',stat);save('window_trials.csv',v)
if __name__=='__main__':run()

