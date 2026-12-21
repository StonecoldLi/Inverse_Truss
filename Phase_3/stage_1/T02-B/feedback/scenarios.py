"""Readiness, request server, inference. Executed in separate audit processes."""
from match import *
H=D/'feedback'
ROOT_SHA='994eeb5f8015a0165b50d16e563372b836af92b608b1674180b770cdedbfccd1'
STRATEGIES=('shared','ignored','restricted','restricted_random','restricted_shared','random_shared','repeat_only','nominal','nominal_random')
def batches():
    for g in G:
        x=trusted(g)
        for key in names(g)[2:]:
            yield g,x,key,spec(key,x)[0]
def code():
    return {f:hashfile(f) for f in ['feedback/scenarios.py','feedback/audit.py','feedback/protocol.md','match.py','physics.py','run.py','packet.py']}
def trusted_A(key):
    need(hashfile('submitted/index.json')==ROOT_SHA,'reviewed index')
    idx=obj('submitted/index.json')
    for k in ('pin.json','match.py','physics.py','packet.py','visible/bindings.json','requests/issued.json'):
        need(hashfile(k)==idx['source'][k],'source '+k)
    f='submitted/'+key+'_A.npz'
    need(hashfile(f)==idx['files'][f],f)
    return data(f)
def policy(x,mode):
    a=actions(x);k=np.array([v[2] for v in a])
    eligible=np.ones(len(a),bool)
    if mode in ('shared','ignored','repeat_only'):eligible=k=='repeat'
    elif mode not in ('nominal','nominal_random'):eligible=k!='new'
    ref=np.full(len(a),'archive',dtype='U10')
    if mode in ('shared','ignored','restricted_shared','random_shared','repeat_only'):ref[k=='repeat']='shared'
    if mode in ('nominal','nominal_random'):ref[k=='new']='nominal'
    weights=np.where(ref=='shared',1/np.sqrt(3),np.where(ref=='nominal',np.sqrt(2),1.))
    return np.flatnonzero(eligible),ref,weights
def ask():
    need(not (H/'issued/index.json').exists(),'issued exists')
    pin={};summary=[]
    for g,x,key,noise in batches():
        A=trusted_A(key);N=len(A['score']);p=psize(x)
        req='requests/'+key+'.npz'
        need(hashfile(req)==obj('requests/issued.json')['files'][key],req)
        old=data(req)['action']
        active=(A['score']>=2.25)&(A['second_gap']<=6)&((A['top']>=0).sum(1)>=2)
        need(np.array_equal(active,old[:,0]>=0),'trigger')
        ix=np.flatnonzero(active)
        u=streams(g,3).random((N+(0 if key.endswith('cal') else 512),2))[-N:,0]
        extra=proposals(x,noise)
        # All methods use the same current hypotheses, held fixed before requesting data.
        before=time.perf_counter()
        ids=A['top'][ix];d=A['d'][ix]
        spread=np.zeros((len(ix),extra.shape[1]))
        for start in range(0,len(ix),128):
            sl=slice(start,start+128);jj=ids[sl];h=d[sl]
            v=extra[jj]*(h/(1-x['rho'][jj]*h))[:,:,None]
            v[jj<0]=np.nan
            spread[sl]=np.nanmax(v,axis=1)-np.nanmin(v,axis=1)
        cost=timems(before)/len(ix)
        def first(values,options):
            peak=values.max(axis=1)
            return options[np.argmax(values>=(peak-tau(peak))[:,None],axis=1)]
        need(np.array_equal(first(spread,np.arange(extra.shape[1])),old[ix,0]),'original pick')
        decisions={}
        for mode in STRATEGIES:
            available,ref,weights=policy(x,mode)
            before=time.perf_counter()
            if mode in ('shared','ignored'):sel=old[ix,2]
            elif mode in ('restricted_random','random_shared','nominal_random'):sel=available[(u[ix]*len(available)).astype(int)]
            else:sel=first(spread[:,available]*weights[available],available)
            choice_ms=timems(before)/len(ix)+(0 if mode in ('shared','ignored','restricted_random','random_shared','nominal_random') else cost)
            need(np.isin(sel,available).all(),'eligible actions')
            if mode=='nominal_random':need(np.array_equal(sel,old[ix,1]),'common random numbers')
            decisions[mode]=np.full(N,-1,dtype='i4')
            decisions[mode][ix]=sel
            decisions[mode+'_ms']=np.array(choice_ms)
            summary.append(dict(batch=key,method=mode,rows=N,triggered=len(ix),allowed=len(available),
                archive=int(sum(ref[sel]=='archive')),shared=int(sum(ref[sel]=='shared')),nominal=int(sum(ref[sel]=='nominal'))))
        f=H/'issued'/(key+'.npz');save(f,**decisions);pin[key]=hashfile(f)
    table(H/'issued/counts.csv',summary)
    dump(H/'issued/index.json',dict(time=now(),code=code(),pin=pin,original=ROOT_SHA))
    return dict(batches=len(pin),strategies=len(summary))
def requests(key):
    idx=obj(H/'issued/index.json');f=H/'issued'/(key+'.npz')
    need(hashfile(f)==idx['pin'][key] and idx['code']==code(),'requests binding')
    return data(f)
def action_fields(x,key,mode,req):
    allowed,ref,_=policy(x,mode)
    active=np.flatnonzero(req>=0);sel=req[active]
    need(np.all(req>=-1) and np.isin(sel,allowed).all(),'out of pool')
    r,l=np.array([k[:2] for k in actions(x)])[sel].T
    sig=scales(x,spec(key,x)[0])[l]
    return dict(ix=active,action=sel,node=x['node_ids'][x['pick'][r]],load=np.array(loads)[l],sigma=sig,ref=ref[sel]),r,l
def reply():
    need(not (H/'observed/index.json').exists(),'observations exist')
    gen=obj('private/generation.json');pins={}
    for g,x,key,noise in batches():
        req=requests(key)
        for v in (g,key):need(hashfile('private/'+v+'.npz')==gen['sha'][v+'.npz'],'simulation inputs')
        y=data('private/'+key+'.npz');ix=y['ix'];rep=y['rep']
        resp=data('private/'+g+'.npz')['responses'];m=len(x['rho'])
        seed=streams(g,4);cal=seed.normal(size=(512,2))
        ids=np.where(ix<4*m,ix%m*4+rep,4*m+rep)
        z=cal if key.endswith('cal') else seed.normal(size=(4*m+512,2))[ids]
        orig=data('visible/'+key+'_repeat.npz')
        for mode in STRATEGIES:
            v,r,l=action_fields(x,key,mode,req[mode]);a=v['ix'];s=v['sigma']
            archived=v['ref']=='archive'
            v.update(current=resp[ix[a],r,l]+z[a,1]*s,archive_ix=np.flatnonzero(archived),
                     healthy=(x['base'][r[archived],l[archived]]+z[a[archived],0]*s[archived]))
            v.update(current_valid=np.ones(len(a),bool),healthy_valid=np.ones(archived.sum(),bool))
            # No synthetic second baseline is released where there is no archive.
            if mode in ('shared','ignored'):
                need(not len(v['healthy']) and all(np.array_equal(v[b],orig[b]) for b in ['action','ix','current','node','load']),'paired repeat')
            name=key+'_'+mode;save(H/'observed'/(name+'.npz'),**v);pins[name]=seal(v)
    dump(H/'observed/index.json',dict(time=now(),pins=pins,request=hashfile(H/'issued/index.json')))
    return len(pins)
def view(x,key,mode,req,initial,v,pin):
    fields,r,l=action_fields(x,key,mode,req)
    need(set(v)==set(fields)|{'current','archive_ix','healthy','current_valid','healthy_valid'},'schema')
    need(all(np.array_equal(v[k],a) for k,a in fields.items()),'channels')
    b=v['ref'];i=fields['ix'];s=v['sigma']
    use=(b=='archive');share=(b=='shared');nom=(b=='nominal')
    need(np.array_equal(v['archive_ix'],np.flatnonzero(use)) and v['healthy'].shape==(use.sum(),),'archived reference')
    for c in ['healthy','current']:
        mask=v[c+'_valid']
        need(mask.dtype==bool and mask.shape==v[c].shape and mask.all() and np.isfinite(v[c]).all(),'missing or invalid observation')
    need(v['current'].shape==i.shape and seal(v)==pin,'observation signature')
    base=np.empty(len(i))
    base[use]=v['healthy']
    if share.any():
        jj=(i[share],r[share],l[share])
        need(initial['base_valid'][jj].all(),'missing initial reference')
        base[share]=initial['baseline'][jj]
    # Explicit nominal branch: no measured healthy value, only one noisy reading.
    base[nom]=x['base'][r[nom],l[nom]]
    return (v['current']-base)/(s*np.where(nom,1.,np.sqrt(2))),r,l,share,nom
def fit():
    need(not (H/'predictions/index.json').exists(),'predictions exist')
    bound=obj(H/'observed/index.json');need(bound['request']==hashfile(H/'issued/index.json'),'observations')
    cuts={};files={}
    for g,x,key,noise in batches():
        A=trusted_A(key);req=requests(key);z=receive(key,x);p=psize(x);rho=x['rho']
        initial=data('visible/'+key+'.npz')
        T=flat(x,p,noise);ext=proposals(x,noise)
        for mode in STRATEGIES:
            name=key+'_'+mode;choice=req[mode]
            q=data(H/'observed'/(name+'.npz'))
            zz,r,l,shared,nominal=view(x,key,mode,choice,initial,q,bound['pins'][name])
            ix=q['ix'];cols=2*r+l
            gls=shared & (mode!='ignored')
            zz[gls]=(zz[gls]-.5*z[ix[gls],cols[gls]])/np.sqrt(.75)
            scale=np.where(gls,1/np.sqrt(3),np.where(nominal,np.sqrt(2),1.))
            out={k:A[k].copy() for k in ('d0','score','top','group','gap','d','ms','solves')}
            out['action']=choice
            # No action means retaining the full initial fit. Update eligible rows only.
            for start in range(0,len(ix),32):
                sl=slice(start,start+32);ids=ix[sl]
                st=time.perf_counter()
                t1=ext[:,choice[ids]].T*scale[sl,None]
                a=zz[sl];b=z[ids];obs=np.c_[b,a];d0=np.linalg.norm(obs,axis=1)
                high=.8/(1-.8*rho);den=np.sum(T*T,axis=1)+t1*t1
                coef=np.divide(b@T.T+a[:,None]*t1,den,out=np.zeros_like(den),where=den*high**2>1e-14).clip(0,high)
                h=coef/(1+rho*coef)
                residual=b[:,None,:]-T*coef[:,:,None]
                R=np.sqrt(np.einsum('ijk,ijk->ij',residual,residual)+(a[:,None]-t1*coef)**2)
                # The allocation of shared block time is separate from the old online timing.
                common=timems(st)/len(ids)
                for k,j in enumerate(ids):
                    st=time.perf_counter();rec=match(R[k],h[k],d0[k])
                    for fld in ('d0','score','top','group','gap','d'):out[fld][j]=rec[fld]
                    out['ms'][j]+=common+timems(st)+float(req[mode+'_ms'])
                    out['solves'][j]+=len(rho)
            ck=g+'_'+noise+'_'+mode
            if key.endswith('cal'):
                need(len(z)==512,'calibration size');cuts[ck]=float(np.sort(out['score'])[487])
            alarm=(out['score']>cuts[ck])&(out['gap']>tau(out['d0']))
            out.update(alarm=alarm.astype(int),refuse=((out['group']==0)|(alarm&(out['group']>3))).astype(int))
            f='feedback/predictions/'+name+'.npz';save(f,**out);files[f]=hashfile(f)
        print(key,len(z),flush=True)
    need(len(cuts)==36 and len(files)==72,'submission coverage')
    dump(H/'predictions/index.json',dict(submitted=now(),version='sensitivity',original=ROOT_SHA,observations=hashfile(H/'observed/index.json'),files=files,thresholds=cuts,code=code()))
    return dict(index=hashfile(H/'predictions/index.json'),thresholds=len(cuts),batches=len(files))
