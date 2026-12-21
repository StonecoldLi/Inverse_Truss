"""Score frozen anonymous predictions only. Holdout is opened here, after checking every method."""
from packet import *
import pandas as pd
from scipy.special import logsumexp
from match import flat
POL=['pick','random','repeat']
METHODS=['A','gridA','D0','B11','A10_D0','D010','A10_B11','B1110','stepA','stepD0','stepB11']
def frozen():
    sub=obj('submitted/index.json')
    for k,h in {**sub['files'],**sub['source']}.items():need(hashfile(k)==h,'frozen '+k)
    for k,h in obj('private/generation.json')['sha'].items():need(hashfile('private/'+k)==h,'targets')
    expected=[]
    for g in G:
        for j,key in enumerate(names(g)):
            for met in (['A'] if j==0 else METHODS if j==1 else METHODS+POL):
                file=f'submitted/{key}_{met}.npz'
                need(file in sub['files'],file)
                expected.append((g,key,met,file))
    need(len(expected)+1==len(sub['files']),'all methods')
    return expected
def posterior(t,rho,z,best):
    # Relative to the healthy likelihood. Evaluate every candidate, in small blocks.
    d=(np.arange(80)+.5)/100
    amp=d/(1-rho[:,None]*d)
    b=-.5*np.sum(t*t,axis=1)[:,None]*amp**2
    pp=[];lower=[];upper=[]
    for off in range(0,len(z),32):
        dot=z[off:off+32]@t.T
        W=dot[:,:,None]*amp+b
        value=logsumexp(W,axis=(1,2))-np.log(W.shape[1]*W.shape[2])
        pp.extend(1/(1+np.exp(-value)))
        w=W[np.arange(len(W)),best[off:off+len(W)]]
        cdf=np.cumsum(np.exp(w-logsumexp(w,axis=1)[:,None]),axis=1)
        lower.extend(d[np.argmax(cdf>=.025,axis=1)])
        upper.extend(d[np.argmax(cdf>=.975,axis=1)])
    return np.array(pp),np.array(lower),np.array(upper)
def third(g,x,checks):
    need(hashfile(source(g))==obj('config.json')['graphs'][g]['inputs_sha'],'nominal input')
    with np.load(source(g),allow_pickle=False) as a:f3=a['H__basis__S_half_F']
    s=Truss(x,f3);f=s.F.ravel()
    a=x['force'][:2].reshape(2,-1).T[s.f]
    b=x['base'][:,:2];u=s.base.ravel()
    ratio=np.linalg.norm(f-a@np.linalg.lstsq(a,f,rcond=None)[0])/np.linalg.norm(f)
    vis=np.linalg.norm(u-b@np.linalg.lstsq(b,u,rcond=None)[0])
    need(ratio>1e-10 and vis>1e-8,'held-out load independence')
    test=[]
    for role in np.unique(x['member_role']):
        ii=np.where(x['member_role']==role)[0]
        for i in [ii[0],ii[len(ii)//2],ii[-1]]:
            for d in (.1,.25,.5,.8):
                ref=s.direct(i,d)-s.u;err=np.linalg.norm(s.inc(i,d)-ref)
                need(err<=1e-6*np.linalg.norm(ref)+1e-11,'holdout rank-one')
                test.append(err)
    checks.append(dict(graph=g,load='S_half',force_ratio=ratio,visible_left_mm=vis,rank=np.linalg.matrix_rank(np.c_[a,f]),direct_n=len(test),max_error_m=max(test),max_balance=max(s.balance)))
    return s
def rows(g,key,method,file,x,y,hold,req,Z):
    noise,n=spec(key,x);v=data(file)
    ids=x['member_ids'];i=y['i'];d=y['d'];N=len(i);idx=np.arange(N)
    need(len(v['d'])==N,'alignment')
    true=i>=0
    report=v['alarm'].astype(bool)&~v['refuse'].astype(bool)
    chosen=(v['group']==1)&report
    best=np.where(chosen,v['top'][:,0],-1);h=np.where(chosen,v['d'][:,0],0.)
    hit=true&(best==i)&chosen
    top_hit=report&true&np.any(v['top']==i[:,None],axis=1)
    need(np.all(hit<=top_hit) and np.isfinite(h).all() and min(h)>=0 and max(h)<=.8+1e-14,'decisions')
    t=hold.T[:,:,0];r=hold.rho
    ref=t[i]*(d/(1-r[i]*d))[:,None]
    pred=t[best]*(h/(1-r[best]*h))[:,None]
    def norm(q):return np.linalg.norm(q,axis=1)
    base=hold.base.ravel()
    raw=norm(ref+base)
    tot=norm((base+ref)-(base+pred))
    inc=norm(ref-pred);no=norm(ref)
    no_tot=norm((base+ref)-base)
    better=(tot<no_tot)&(inc<no)
    weak=np.max(abs(ref),axis=1)<.01
    actions_idx=v.get('action',np.full(N,-1))
    pool=actions(x)
    ab=np.where(hit,abs(d-h),np.nan)
    screen=v.get('screen')
    size=np.count_nonzero(v['top']>=0,axis=1)
    ordered=['|'.join(ids[a[a>=0]]) if ok else '' for a,ok in zip(v['top'],report)]
    rep=y['rep']
    dd=dict(graph=g,points=n,noise=noise,method=method,row=idx+1,
        member=np.where(true,ids[i],''),role=np.where(true,x['member_role'][i],'healthy'),d=d,rep=rep,
        scope=np.select([~true,(d==.1)|(d==.25),(d==.5)|(d==.8)],['healthy','primary','strong'],default='boundary'),
        trigger=(req>=0).astype(int),action=actions_idx,kind=[pool[j][2] if j>=0 else '' for j in actions_idx],
        alarm=v['alarm'],best=np.where(chosen,ids[best],''),top=ordered,top_n=size*report,first_n=v['group'],
        hit=hit.astype(int),top_hit=top_hit.astype(int),estimate=np.where(chosen,h,np.nan),error=ab,
        issued=chosen.astype(int),valid=(hit&np.isfinite(h)).astype(int),err05=(ab<=.05).astype(int),err1e6=(ab<=1e-6).astype(int),
        l1=np.where(hit,abs(d-h),d+h),refusal=v['refuse'],failed=np.zeros(N,int),wrong=(chosen&~hit).astype(int),
        budget=np.sum(screen>=0,axis=1) if screen is not None else len(ids),
        in_screen=(true&np.any(screen==i[:,None],axis=1)).astype(int) if screen is not None else true.astype(int),
        ms=v['ms'],candidate_fits=v['solves'],score=v['score'],
        third_total_mm=raw,third_delta_mm=no,healthy_total_error_mm=no_tot,healthy_delta_error_mm=no,
        predicted_total_error_mm=tot,predicted_delta_error_mm=inc,improved=better.astype(int),weak=(weak&true).astype(int),kept_healthy=(~chosen).astype(int))
    if method=='A' and noise!='none':
        prob,lo,hi=posterior(flat(x,n,noise),x['rho'],Z,best)
        dd.update(probability=prob,brier=(prob-true)**2,low95=np.where(chosen,lo,np.nan),high95=np.where(chosen,hi,np.nan),
            covered95=(hit&(lo<=d)&(d<=hi)).astype(int),width95=np.where(chosen,hi-lo,np.nan))
    return pd.DataFrame(dd)
def main():
    # A scored tree is a record, never a fresh scoring destination.
    if any((D/k).exists() for k in ('validation/holdout_open.json','cases.csv','feedback/holdout')):
        raise FileExistsError('Existing holdout history. Replay only in a clean execution directory.')
    expected=frozen()
    checked=now()
    digest=hashfile('submitted/index.json')
    event=dict(submitted=obj('submitted/index.json')['submitted'],index_sha=digest,verified_before_open=checked,files=len(expected))
    with path('validation/holdout_open.json').open('x',encoding='utf8') as f:
        json.dump(dict(**event,events=[event]),f,indent=2)
    checks=[];total=0;front=True
    with path('cases.csv').open('w',encoding='utf-8-sig',newline='') as out:
        for g in G:
            x=trusted(g);s=third(g,x,checks)
            for key in names(g):
                if key.endswith('_cal'):continue
                y=data('private/'+key+'.npz');Z=receive(key,x)
                req=data('requests/'+key+'.npz')['action'][:,0] if key.endswith('eval') else np.full(len(Z),-1)
                for graph,k,met,file in expected:
                    if k!=key:continue
                    df=rows(g,key,met,file,x,y,s,req,Z)
                    for col in ['probability','brier','low95','high95','covered95','width95']:
                        if col not in df:df[col]=np.nan
                    df.to_csv(out,index=False,header=front);front=False;total+=len(df)
                print(key,total,flush=True)
    table('validation/third.csv',checks)
    need(hashfile('submitted/index.json')==digest,'submission unchanged')
    return dict(rows=total,cases=hashfile('cases.csv'),submission=digest)
