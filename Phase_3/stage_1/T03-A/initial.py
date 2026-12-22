from common import *
import numpy as np
import math
from observations import inference,standard,check
def valid(x,v):
    keys={'current','baseline','base_valid','current_valid','sigma'}
    need(set(v)==keys,'unknown visible field')
    a=v['baseline'];n=len(a);expected=(n,len(x['pick']),2)
    for key in ('base_valid','current_valid'):
        m=v[key];need(m.dtype==bool and m.shape==expected and m.all(),'mask')
    for key in ('current','baseline'):
        m=v[key];need(m.dtype==np.float64 and m.shape==expected and np.isfinite(m).all(),'reading')
    s=v['sigma'];need(s.shape==(n,2) and np.all((s==.01).all(1)|(s==x['sigma']).all(1)),'scale')
    return (v['current']-a)/(np.sqrt(2)*s[:,None,:])
def complete(r,cap,t):
    ix=np.argsort(r);w=r[ix];ends=[];k=0
    while k<min(len(w),cap):
        k=np.searchsorted(w,w[k]+t,side='right')
        ends.append(k)
    return ix,ends
def rank(r,h,z,idx):
    size=len(r)
    if not size:
        return dict(score=0.,d0=z,gap=0.,group=0,top=np.full(3,-1),d=np.zeros(3),order=np.full(10,-1),resid=np.full(10,np.inf))
    ix,e=complete(r,10,1e-7+1e-10*z)
    def take(n):return ix[:max([0]+[k for k in e if k<=n])]
    a=take(3);b=take(10);pad=lambda x,n,c:np.pad(x,(0,n-len(x)),constant_values=c)
    return dict(score=max(z*z-r[ix[0]]**2,0.),d0=z,gap=z-r[ix[0]],group=e[0],top=pad(idx[a],3,-1),d=pad(h[a],3,0.),
        order=pad(idx[b],10,-1),resid=pad(r[b],10,np.inf))
def project(t,rho,y,idx):
    mat=t[idx];rho=rho[idx]
    ss=np.einsum('ij,ij->i',mat,mat);bound=.8/(1-.8*rho)
    c=np.divide(mat@y,ss,where=ss*bound**2>1e-14,out=np.zeros_like(ss)).clip(0,bound)
    return rank(np.linalg.norm(y-mat*c[:,None],axis=1),np.clip(c/(1+rho*c),0.,.8),np.linalg.norm(y),idx)
def shortlist(scores):
    a,b=complete(-scores,10,1e-7+1e-10*np.max(abs(scores)))
    return a[:max([0]+[i for i in b if i<=10])]
def graph_fit(g,x,v,screen=None):
    z=standard(check(v,len(x['pick']),x['sigma']));answers=[];cache={};rho=x['rho'];full=np.arange(len(rho))
    for j,y in enumerate(z):
        s=tuple(v['sigma_mm'][j])
        if s not in cache:cache[s]=(x['T']/(np.sqrt(2)*np.array(s))).reshape(len(rho),-1)
        t=time.perf_counter();idx=full if screen is None else shortlist(screen[j])
        a=project(cache[s],rho,y.ravel(),idx)
        a['ms']=ms(t);a['count']=len(idx)
        if screen is not None:a['screen']=np.pad(idx,(0,10-len(idx)),constant_values=-1)
        answers.append(a)
    return {k:np.array([r[k] for r in answers]) for k in answers[0]}
def a0():
    costs=[];files={}
    for g in ids():
        t=time.perf_counter();x=load('registry/'+g+'.npz');v=inference(g,x)
        setup=ms(t);t=time.perf_counter();a=graph_fit(g,x,v)
        elapsed=ms(t);f='a0/'+g+'.npz';save(f,**a);files[f]=hashfile(f)
        costs.append(dict(g=g,n=len(a['ms']),read_ms=setup,batch_ms=elapsed,median_ms=np.median(a['ms']),p95_ms=np.percentile(a['ms'],95),candidate_count=a['count'].sum()))
    table('a0/time.csv',costs);dump('a0/index.json',files)
    return dict(graphs=len(files),rows=sum(r['n'] for r in costs))
def c10():
    checks=[];files={}
    for g in ids():
        x=load('registry/'+g+'.npz');v=inference(g,x)
        screen=load('nn/'+g+'.npz')['B_logits'].astype(float)
        a=graph_fit(g,x,v,screen)
        f='c10/'+g+'.npz';save(f,**a);files[f]=hashfile(f)
        b=load('a0/'+g+'.npz')
        need(np.max(a['score']-b['score'])<1e-7 and np.all(a['count']<=10),g)
        selected=np.any((b['top'][:,0,None]==a['screen'])&(a['screen']>=0),axis=1)&(b['group']==1)
        need(np.array_equal(b['top'][selected,0],a['top'][selected,0]),'screen')
        # Equal-budget physical nomination then exact FE re-evaluation on the selected support.
        idx=b['order'];same=0;eligible=0;cost=[]
        for j,y in enumerate(standard(v)):
            q=idx[j,idx[j]>=0]
            if len(q):
                mat=(x['T']/(np.sqrt(2)*v['sigma_mm'][j])).reshape(len(x['rho']),-1)
                t=time.perf_counter();ans=project(mat,x['rho'],y.ravel(),q);cost.append(ms(t));eligible+=1
                same+=int(set(ans['top'])==set(b['top'][j]) and abs(ans['score']-b['score'][j])<1e-7)
        need(same==eligible,'physical truncation')
        checks.append(dict(g=g,n=len(idx),physical_nonempty=eligible,physical_same=same,physical_median_ms=np.median(cost),
            c_covers_A_first=selected.sum(),c_same_when_in=int((b['top'][selected,0]==a['top'][selected,0]).sum()),
            c_empty=sum(a['count']==0),c_p50_ms=np.median(a['ms']),c_p95_ms=np.percentile(a['ms'],95)))
    table('c10/truncation.csv',checks);dump('c10/index.json',files)
    return dict(graphs=len(files),rows=sum(c['n'] for c in checks))
def audit():
    import pandas as pd
    from create import FE,rng
    cases=read('private/cases.csv');u=pd.DataFrame(cases);u['d']=u.d.astype(float)
    select=pd.DataFrame(read('private/selected.csv'));legacy={(r['tag'],r['member']) for r in read('exclude.csv')}
    v=u[u.noise!='clean'];tr=v[v.pool!='dev'];dev=v[v.pool=='dev'];dt=dev[dev.noise=='main']
    need(len(tr)==3750 and len(dt)==1200 and len(dev)==2400 and len(u)==6211,'denominator')
    need(not select.duplicated(['g','member']).any() and len(select)==930,'physical groups')
    need(tr.groupby(['kind','pool']).size().to_dict()=={('bias','fit'):450,('bias','held'):450,('healthy','fit'):200,('healthy','held'):100,('pair','fit'):200,('pair','held'):100,('single','fit'):1800,('single','held'):450},'groups')
    need(len(tr[tr.kind=='single'])==2250 and len(dt[(dt.kind=='single')&(dt.d<=.25)])==360 and len(dt[dt.d>.25])==360,'scopes')
    label=u[u.noise!='clean'].copy()
    for k in ('baseline_id','innovation_id','group'):
        need((label.groupby(k)[['g','parent','pool','fold','group']].nunique()<=1).all().all(),k)
    for key in ['member','member2']:
        for q in cases:
            if q[key]:need((q['tag'],q[key]) not in legacy,q)
    owners=select.set_index(['g','member']).pool.to_dict()
    need(all(owners[q['g'],q[k]]==q['pool'] for q in cases if q['kind']!='blind' for k in ('member','member2') if q[k]),'ownership')
    need(sorted((q['tag'],q['member'],q['d']) for q in cases if q['kind']=='blind')==
         sorted(('dev_F1_S1_01',k['member'],str(float(k['d']))) for k in read('private/blind_keys.csv')),'separate blind keys')
    need((tr[tr.kind=='bias'].groupby(['g','effect']).size()==12).all(),'bias')
    need((select.groupby(['g','role','pool']).size().reset_index(name='n').apply(lambda a:a.n==(8 if a.pool=='fit' else 2),axis=1)).all(),'selection')
    devrows=dev.groupby(['g','kind','group','d']).noise.nunique();need((devrows==2).all(),'paired scale')
    stats=[];positive=[];blind=[];errors=[];neg=[]
    for g in ids():
        x=load('registry/'+g+'.npz');o=load('private/raw/visible/'+g+'.npz');z=valid(x,o);a=load('a0/'+g+'.npz')
        rec=[q for q in cases if q['g']==g]
        need(len(rec)==len(z),'packet')
        for field in ('base_valid','current_valid','sigma','current','baseline','hidden'):
            y={k:w.copy() for k,w in o.items()}
            if field=='hidden':y['truth']=0
            elif field=='sigma':y[field][0,0]*=1.123
            elif field.endswith('valid'):y[field][0,0,0]=False
            else:y[field][0,0,0]=np.nan
            try:valid(x,y)
            except ValueError:neg.append(dict(g=g,case=field,rejected=1))
            else:raise ValueError(field)
        # Physically permute node and bar arrays, reverse endpoints, and swap load blocks.
        r=rng(g,7);pn=r.permutation(len(x['xyz_m']));inv=np.argsort(pn);pe=r.permutation(len(x['rho']));back=np.argsort(pe)
        y={k:w.copy() for k,w in x.items()}
        y['xyz_m']=x['xyz_m'][pn];y['force']=x['force'][::-1,pn];y['pick']=inv[x['pick']]
        need(np.array_equal(pn[y['pick']],x['pick']),'sensor order')
        y['connectivity']=inv[x['connectivity'][pe,::-1]]
        for field in ('length_m','area_m2','E_Pa'):y[field]=x[field][pe]
        y['fixed']=np.sort(inv[x['fixed']//3]*3+x['fixed']%3)
        fe=FE(y,y['fixed'])
        rms=max(abs(x['sigma']-fe.sigma[::-1]));need(rms<1.e-9,(g,rms))
        T,rho=fe.templates()
        terr=np.max(abs(T[back,:,::-1]-x['T']))
        need(terr<1e-7 and np.max(abs(rho[back]-x['rho']))<1e-8,(g,terr))
        h=0;d=0;dz=0
        for j,q in enumerate(rec):
            need(int(q['row'])==j and q['baseline_id']==sha(o['baseline'][j].tobytes()),q)
            if q['noise']!='clean':
                need(np.linalg.norm(z[j])>0,'zero shortcut')
                idx=int(q['stream']);noise=rng(g,idx).standard_normal((2,len(x['pick']),2))
                need(sha(noise.tobytes())==q['innovation_id'] and np.array_equal(x['base']+noise[0]*o['sigma'][j],o['baseline'][j]),'paired noise')
                need(not np.array_equal(noise[0],noise[1]),q['group'])
                if int(q['i'])<0:h+=1
                else:d+=1
            if q['kind'] in ('clean','blind'):
                i=int(q['i']);pred=a['top'][j,0];ok=a['group'][j]==1 and pred==i and abs(a['d'][j,0]-float(q['d']))<1e-6 and a['gap'][j]>1e-7
                row=dict(g=g,row=j,member=q['member'],d=q['d'],predicted=x['member_ids'][pred] if pred>=0 else '',estimated=a['d'][j,0],D0=a['d0'][j],group=a['group'][j],unique_hit=int(ok))
                if q['kind']=='clean':need(ok,row);positive.append(row)
                else:need(a['d0'][j]<1e-7 and not ok,row);blind.append(row)
        stats.append(dict(g=g,healthy=h,damaged=d,nonclean_zero=dz,scale_error_mm=rms,template_error_mm=terr,points_mapped=len(x['pick']),paired_rows=len(z)))
    need(len(positive)==25 and len(blind)==36 and len(neg)==330,'controls')
    for file,vv in [('controls/clean',positive),('controls/blind',blind),('controls/packet',stats),('controls/reject',neg)]:table(file+'.csv',vv)
    u.groupby(['pool','noise','kind','effect']).size().reset_index(name='n').to_csv('controls/counts.csv',index=False)
    summary=dict(healthy=300,train_single=2250,train_pairs=300,bias=900,dev_primary=360,dev_strong=360,dev_healthy=360,dev_pair=120,
        control_clean=25,blind=36,excluded=75,unique_baselines=label.baseline_id.nunique(),unique_noise=label.innovation_id.nunique(),overlap=0,negative=len(neg))
    dump('controls/audit.json',summary)
    return summary
