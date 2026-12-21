"""Independent quadratic reduction audit using only the registered templates and visible data."""
import csv
from pathlib import Path
import numpy as np

EXTRA=('shared','ignored','restricted','restricted_random','restricted_shared',
       'random_shared','repeat_only','nominal','nominal_random')
POL=('pick','random','repeat')+EXTRA
ALL=('A',)+POL
DUP={'shared','restricted_shared','random_shared','repeat_only'}
BOTH={'restricted','restricted_random','restricted_shared','random_shared'}

def require(test,where):
    if not test: raise ValueError(str(where))

def equal(a,b,field):
    a,b=np.asarray(a),np.asarray(b)
    mismatch=np.where(np.atleast_1d(a!=b))
    if a.shape!=b.shape or mismatch[0].size:
        raise ValueError((field,a.shape,b.shape,mismatch[0][:20]+1))

def read_np(f):
    with np.load(f,allow_pickle=False) as a:return dict(a)

def channels(n,p):
    nodes=np.r_[np.arange(p,n),np.arange(p),np.arange(p)].repeat(2)
    forces=np.r_[np.tile([0,1],n-p),np.tile([2,3],p),np.tile([0,1],p)]
    return nodes,forces

def solution(cross,norm_t,observed,rho):
    # Response of a candidate is c * T. Maximize reduction 2 c <T,z> - c^2 <T,T>.
    maximum=1/(1.25-rho)
    c=np.zeros_like(cross)
    np.divide(cross,norm_t,out=c,where=norm_t*maximum**2>1.e-14)
    c=np.minimum(np.maximum(c,0.),maximum)
    reduction=c*(2*cross-norm_t*c)
    i=np.arange(len(observed))
    d0=np.sqrt(observed)
    tol=1.e-7+1.e-10*d0
    # Only three complete positions can be reported. Count all tied candidates, including the fourth.
    idx=np.argpartition(-reduction,3,axis=1)[:,:4]
    v=np.take_along_axis(reduction,idx,1)
    order=np.argsort(-v,axis=1)
    rank=np.take_along_axis(idx,order,1)[:,:3]
    gains=np.take_along_axis(reduction,rank,1)
    r=np.sqrt(np.maximum(observed[:,None]-gains,0))
    size=np.zeros(len(c),int)
    for k in range(3):
        hit=(size==k)
        end=observed[hit]-(r[hit,k]+tol[hit])**2
        tail=(reduction[hit]>=end[:,None]).sum(axis=1)
        if k==0:first=tail.copy()
        size[hit]=np.where(tail>3,k,tail)
    take=np.arange(3)<size[:,None]
    coef=np.take_along_axis(c,rank,1)
    return dict(d0=d0,score=gains[:,0],gap=d0-r[:,0],group=first,
                top=np.where(take,rank,-1),d=np.where(take,coef/(1+rho[rank]*coef),0.),
                second_gap=gains[:,0]-gains[:,1])

def select(ini,extra,rho,coins,p):
    eligible=(ini['score']>=2.25)&(ini['second_gap']<=6)&(ini['top'][:,1]>=0)
    ix=np.flatnonzero(eligible)
    choices={m:np.full(len(eligible),-1,dtype=np.int32) for m in ALL}
    n=extra.shape[1]
    for left in range(0,len(ix),128):
        batch=ix[left:left+128]
        k=ini['top'][batch]
        coeff=ini['d'][batch]/(1-rho[k]*ini['d'][batch])
        values=coeff[:,:,None]*extra[k]
        values[:,2]=np.where((k[:,2]==-1)[:,None],values[:,0],values[:,2])
        dif=np.maximum.reduce([abs(values[:,a]-values[:,b]) for a,b in ((0,1),(0,2),(1,2))])
        for m in POL:
            start=n-4*p if m in BOTH else 0
            if m in ('repeat_only','shared','ignored','repeat'):start=n-2*p
            if m in ('repeat','shared','ignored'):
                selection=(coins[batch,1]*(n-start)).astype(int)
            elif m in ('random','restricted_random','random_shared','nominal_random'):
                selection=(coins[batch,0]*(n-start)).astype(int)
            else:
                u=dif[:,start:].copy()
                if m in DUP:u[:,-2*p:]/=np.sqrt(3)
                if m=='nominal':u[:,:-4*p]*=np.sqrt(2)
                best=u.max(axis=1,keepdims=True)
                selection=(u>=best-(1.e-7+best*1.e-10)).argmax(axis=1)
            choices[m][batch]=selection+start
    return choices

def response(raw,mod,rho,meas,action,pts,forces,model,design,z,t,method):
    # Dimensionless per-reading units. Initial precision is 1/2. For a repeated reference
    # replace the matched diagonal 1/2 by the 2x2 precision matrix [[2,-1],[-1,2]]/3.
    ids=np.flatnonzero(action>=0)
    equal(ids,meas['ix'],(method,'ids'))
    equal(action[ids],meas['action'],(method,'action'))
    n=len(ids)
    node=pts[action[ids]]
    load=forces[action[ids]]
    p=raw['baseline'].shape[1]
    use=(method in DUP or method=='ignored')&(node<p)&(load<2)
    nom=method.startswith('nominal')&(node>=p)
    archive=~(use|nom)
    if method in EXTRA:
        equal(meas['ref'],np.select([nom,use],['nominal','shared'],default='archive'),method+' ref')
        equal(meas['archive_ix'],np.flatnonzero(archive),method+' archive')
        ref=np.empty(n)
        ref[archive]=meas['healthy']
        ref[nom]=model['base'][node[nom],load[nom]]
        ref[use]=raw['baseline'][ids[use],node[use],load[use]]
    else:ref=meas['baseline']
    y=(meas['current']-ref)/meas['sigma']
    w=np.where(nom,1.,.5)
    shared=np.flatnonzero(use&(method!='ignored'))
    adj=2*node[shared]+load[shared]
    template=t[:,adj].T
    prev=z[ids[shared],adj]
    cross,norm,obs=design
    a=mod[:,action[ids]].T
    b=cross[ids]+(y*w)[:,None]*a
    q=norm[None,:]+w[:,None]*a**2
    u=obs[ids]+w*y**2
    # The two modeled values are identical. The average carries the information.
    b[shared]-=((y[shared]+prev)/6)[:,None]*template
    q[shared]-=template**2/3
    u[shared]+=(prev**2-4*prev*y[shared]+y[shared]**2)/6
    return ids,solution(b,q,u,rho)

def classify(fit,cut):
    alert=(fit['score']>cut)&(fit['gap']>1e-7+fit['d0']*1e-10)
    fit.update(alarm=alert,refuse=(fit['group']==0)|(alert&(fit['group']>3)))

def savecsv(path,rows):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main(base,out):
    rows=[]
    for g,p,seed in [('C2',8,211251),('F1',12,211252)]:
        model=read_np(base/'registry'/(g+'.npz'))
        rho=model['rho']
        n=len(model['pick'])
        pts,forces=channels(n,p)
        for ns in ('main','fixed'):
            sig=np.maximum(0.005*np.sqrt(np.mean(model['base']**2,axis=0)),.01) if ns=='main' else np.full(4,.01)
            mod=model['T'][:,pts,forces]/sig[forces]
            t=(model['T'][:,:p,:2]/sig[:2]).reshape(len(rho),2*p)
            rng=np.random.Generator(np.random.PCG64([seed,3]))
            cutoff={}
            for split in ('cal','eval'):
                key=g+'_'+ns+'_'+split
                raw=read_np(base/'visible'/(key+'.npz'))
                z=((raw['current']-raw['baseline'])/sig[:2]).reshape(-1,2*p)
                # Independently refit the initial observations before opening any requested scalar.
                design=(.5*(z@t.T),.5*np.sum(t**2,axis=1),.5*np.sum(z**2,axis=1))
                ini=solution(*design,rho)
                choices=select(ini,mod/np.sqrt(2),rho,rng.random((len(z),2)),p)
                for m in ALL:
                    fit={k:x.copy() for k,x in ini.items()}
                    if m!='A':
                        folder='visible' if m in POL[:3] else 'feedback/observed'
                        packet=read_np(base/folder/(key+'_'+m+'.npz'))
                        ix,updated=response(raw,mod,rho,packet,choices[m],pts,forces,model,design,z,t,m)
                        for k,values in updated.items():fit[k][ix]=values
                    if split=='cal':
                        require(len(z)==512,key)
                        cutoff[m]=float(np.partition(fit['score'],487)[487])
                    classify(fit,cutoff[m])
                    fit.update(action=choices[m],trigger=choices['pick']>=0)
                    with (out/(key+'_'+m+'.npz')).open('xb') as file:
                        np.savez_compressed(file,**fit)
                    rows.append(dict(batch=key,method=m,n=len(z),cut=cutoff[m],
                                     alarm=int(fit['alarm'].sum()),trigger=int(fit['trigger'].sum())))
                print(key,len(z),flush=True)
    savecsv(out/'forecast.csv',rows)
    return dict(batches=len(rows),rows=sum(a['n'] for a in rows),rules=52)
