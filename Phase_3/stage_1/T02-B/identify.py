"""Constrained prediction process. Order requests, then fit and freeze without labels."""
from match import *
policies=['pick','random','repeat']
def ask():
    pins={}
    for g in G:
        x=trusted(g);p=psize(x)
        for key in names(g)[2:]:
            noise,n=spec(key,x);Z=receive(key,x)
            rng=streams(g,3);coins=rng.random((len(Z),2)) if key.endswith('cal') else rng.random((512+len(Z),2))[512:]
            t=flat(x,p,noise);extra=proposals(x,noise)
            selected=[];timer=[]
            for y,c in zip(Z,coins):
                r,h=project(t,x['rho'],y)
                a=match(r,h,np.linalg.norm(y))
                start=time.perf_counter()
                selected.append(choose(a,x,extra,c));timer.append(timems(start))
            fn='requests/'+key+'.npz'
            save(fn,action=np.array(selected),ms=np.array(timer))
            pins[key]=hashfile(fn)
            print(key,len(selected),sum(v[0]>=0 for v in selected))
    dump('requests/issued.json',dict(time=now(),files=pins,code={v:hashfile(v) for v in ('identify.py','match.py','packet.py')}))
    return pins
def proxies(g,x):
    refs=obj('proxy_pin.json');proxy={}
    for key,src in [('D0','proxy0a'),('B11','proxy11')]:
        path=src+'/'+g+'.npz'
        need(hashfile(path)==refs[path],'wire')
        v=data(path)
        need(all(np.array_equal(v[k],x[k]) for k in ('member_ids','node_ids')),'mapping')
        need(np.allclose(v['d'],np.arange(9)/10,atol=1e-14,rtol=0) and np.max(abs(v['delta'][0]))<1e-12,'grid')
        need(v['delta'].shape==(9,len(x['rho']),len(x['xyz_m']),2) and v['grad'].shape==v['delta'].shape[1:] and all(np.isfinite(v[k]).all() for k in ('grad','delta')),'candidate grid')
        proxy[key]=v
    return proxy
def decide(rows,threshold):
    for row in rows:
        row['alarm']=int(row['gap']>tau(row['d0']) and row['score']>threshold)
        row['refuse']=int(row['group']==0 or row['alarm'] and row['group']>3)
def fit():
    issued=obj('requests/issued.json')
    for k,v in issued['code'].items():need(hashfile(k)==v,'action code')
    need(not (D/'submitted/index.json').exists(),'submission exists')
    returned=obj('visible/supplement.json')
    files={};cuts={};setup={};inputs={}
    for g in G:
        start=time.perf_counter();x=trusted(g);proxy=proxies(g,x);p=psize(x)
        setup[g]=dict(read_ms=timems(start))
        for key in names(g):
            start=time.perf_counter()
            noise,n=spec(key,x);Z=receive(key,x)
            inputs[key]=dict(rows=len(Z),receive_ms=timems(start))
            start=time.perf_counter();t=flat(x,n,noise)
            if n==p:grids,grads=methods(x,noise,proxy)
            if noise!='none':
                reqfile='requests/'+key+'.npz'
                need(hashfile(reqfile)==issued['files'][key],'request')
                req=data(reqfile);action=req['action'];ext=proposals(x,noise)
                delta=np.full(action.shape,np.nan)
                for k,lab in enumerate(policies):
                    file='visible/'+key+'_'+lab+'.npz'
                    q=data(file)
                    delta[q['ix'],k]=accept_extra(x,key,action[:,k],q,returned[key+'_'+lab])
            inputs[key]['assemble_ms']=timems(start)
            out={}
            for j,z in enumerate(Z):
                if n!=p:
                    st=time.perf_counter();r,h=project(t,x['rho'],z)
                    add(out,'A',match(r,h,np.linalg.norm(z)),timems(st),len(t))
                else:compare(z,t,x['rho'],grids,grads,out)
                if noise=='none':continue
                a=out['A'][-1]
                need((a['score']>=2.25 and a['second_gap']<=6 and sum(a['top']>=0)>=2)==(action[j,0]>=0),'trigger')
                for k,lab in enumerate(policies):
                    i=action[j,k]
                    if i<0:r=a.copy();nfit=0;ms=0.
                    else:
                        st=time.perf_counter()
                        z1=np.append(z,delta[j,k]);t1=np.c_[t,ext[:,i]]
                        r1,h1=project(t1,x['rho'],z1)
                        r=match(r1,h1,np.linalg.norm(z1));nfit=len(t);ms=timems(st)
                    r['action']=i
                    add(out,lab,r,a['ms']+ms+req['ms'][j],len(t)+nfit)
            for name,rows in out.items():
                ck=g+'_'+noise+'_'+name
                if key.endswith('cal'):
                    scores=sorted(v['score'] for v in rows);need(len(scores)==512,'calibration')
                    cuts[ck]=scores[487]
                decide(rows,cuts[ck] if noise!='none' else 0.)
                file='submitted/'+key+'_'+name+'.npz'
                save_rows(file,rows);files[file]=hashfile(file)
            print(key,len(Z),len(out),flush=True)
    dump('submitted/calibration.json',cuts)
    files['submitted/calibration.json']=hashfile('submitted/calibration.json')
    dump('submitted/index.json',dict(submitted=now(),files=files,setup=setup,inputs=inputs,source={v:hashfile(v) for v in ['run.py','physics.py','identify.py','match.py','packet.py','proxy_pin.json','pin.json','requests/issued.json','visible/bindings.json','visible/supplement.json']}))
    return dict(submitted=hashfile('submitted/index.json'),files=len(files))
def repair():
    """Refresh active measurements only. Bind the unchanged submissions by digest."""
    previous=hashfile('submitted/index.json')
    sub=obj('submitted/index.json');cuts=obj('submitted/calibration.json')
    for k,v in sub['files'].items():need(hashfile(k)==v,k)
    for k,v in sub['source'].items():
        if k not in ('identify.py','match.py','requests/issued.json','visible/supplement.json'):
            need(hashfile(k)==v,k)
    issued=obj('requests/issued.json')
    for k,v in issued['code'].items():need(hashfile(k)==v,'action code')
    ret=obj('visible/supplement.json')
    changes={};renewed={}
    for g in G:
        x=trusted(g)
        for key in names(g)[2:]:
            noise,n=spec(key,x);Z=receive(key,x);t=flat(x,n,noise);ext=proposals(x,noise)
            reqfile='requests/'+key+'.npz'
            need(hashfile(reqfile)==issued['files'][key],'request digest')
            req=data(reqfile);act=req['action']
            alpha=data('submitted/'+key+'_A.npz')
            delta=np.full(len(Z),np.nan)
            for k,lab in enumerate(policies):
                file='visible/'+key+'_'+lab+'.npz';v=data(file)
                val=accept_extra(x,key,act[:,k],v,ret[key+'_'+lab])
                old=data('submitted/'+key+'_'+lab+'.npz')['action']
                need(np.array_equal(act[:,k]>=0,old>=0),'unchanged trigger')
                if k:need(np.array_equal(act[:,k],old),'unchanged control')
                else:
                    delta[v['ix']]=val
                    changes[key]=[dict(index0=int(i),old=int(old[i]),new=int(act[i,0])) for i in np.flatnonzero(old!=act[:,0])]
            records=[]
            for j,z in enumerate(Z):
                i=act[j,0]
                if i<0:
                    item={k:alpha[k][j] for k in ('score','d0','gap','group','top','d','second_gap')}
                    ms=0.;count=len(t)
                else:
                    start=time.perf_counter()
                    zz=np.append(z,delta[j]);rr,hh=project(np.c_[t,ext[:,i]],x['rho'],zz)
                    item=match(rr,hh,np.linalg.norm(zz));ms=timems(start);count=2*len(t)
                item.update(ms=ms+alpha['ms'][j]+req['ms'][j],solves=count,action=i)
                records.append(item)
            ck=g+'_'+noise+'_pick'
            if key.endswith('cal'):cuts[ck]=sorted(r['score'] for r in records)[487]
            decide(records,cuts[ck])
            renewed['submitted/'+key+'_pick.npz']=records
    for file,records in renewed.items():
        save_rows(file,records);sub['files'][file]=hashfile(file)
    dump('submitted/calibration.json',cuts)
    sub['files']['submitted/calibration.json']=hashfile('submitted/calibration.json')
    sub.update(previous=previous,submitted=now(),action_changes=changes,source={k:hashfile(k) for k in sub['source']})
    dump('submitted/index.json',sub)
    return dict(previous=previous,submitted=hashfile('submitted/index.json'),changes={k:len(a) for k,a in changes.items()})
def main():
    return {'ask':ask,'fit':fit,'repair':repair}[sys.argv[2]]()
