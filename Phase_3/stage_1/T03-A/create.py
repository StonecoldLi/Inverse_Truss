"""Registration, immutable group assignments, and a separate simulation side."""
from common import *
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from itertools import combinations
from collections import Counter
roles=('upper_chord','lower_chord','web')
def rng(g,k):return np.random.default_rng([11,int(g),k])
def fps(x):
    nodes=x['free'][x['free']%3==2]//3
    points=x['xyz_m'][nodes];l=[];dist=np.full(len(nodes),np.inf)
    for j in range((len(nodes)+9)//10):
        z=np.argmax(dist);l.append(nodes[z])
        dist=np.minimum(dist,((points-points[z])**2).sum(1));dist[z]=-1
    return np.array(l)
class FE:
    def __init__(self,x,fixed):
        self.x=x;ij=x['connectivity'];L=x['length_m'];xyz=x['xyz_m']
        v=xyz[ij[:,1]]-xyz[ij[:,0]]
        need(np.max(abs(np.linalg.norm(v,axis=1)-L))<1e-11,'length')
        a=v/L[:,None];m=len(L)
        free=np.setdiff1d(np.arange(xyz.size),fixed)
        b=sparse.csr_matrix((np.c_[-a,a].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
        k=x['area_m2']*x['E_Pa']/L
        need(np.isfinite(k).all() and min(k)>0,'stiffness')
        K=(b.T@sparse.diags(k)@b).tocsc();self.lu=splu(K)
        piv=abs(self.lu.U.diagonal());need(piv.min()>piv.max()*1e-12,'unstable')
        self.f=x['force'].reshape(2,-1).T[free]
        u=self.lu.solve(self.f)
        self.balance=np.max(np.linalg.norm(K@u-self.f,axis=0)/np.linalg.norm(self.f,axis=0))
        need(self.balance<1.e-9,'balance')
        self.k=k;self.b=b;self.N=k[:,None]*(b@u)
        self.sl=np.searchsorted(free,x['pick']*3+2)
        need(np.array_equal(free[self.sl],x['pick']*3+2),'supports')
        self.base=u[self.sl]*1000
        self.sigma=np.maximum(.01,.005*np.sqrt(np.mean((u[free%3==2]*1000)**2,axis=0)))
    def templates(self):
        p=len(self.sl);m=len(self.k);r=np.empty(m);T=np.empty((m,p,2))
        for start in range(0,m,96):
            sl=slice(start,start+96)
            b=self.b[sl].toarray()
            v=self.lu.solve(b.T).T
            r[sl]=self.k[sl]*np.sum(b*v,axis=1)
            T[sl]=1000*v[:,self.sl,None]*self.N[sl,None,:]
        need(np.max(r)<=1+1e-8 and np.min(r)>0,'Schur')
        return T,r
    def direct(self,members,rates):
        k=self.k.copy();k[members]*=1-np.array(rates)
        K=(self.b.T@sparse.diags(k)@self.b).tocsc()
        u=splu(K).solve(self.f)
        need(max(np.linalg.norm(K@u-self.f,axis=0)/np.linalg.norm(self.f,axis=0))<1e-9,'direct')
        return u[self.sl]*1000
def register():
    need(not (D/'config.json').exists(),'registration exists')
    docs=[TODO,*[D.parent/f/'decision.md' for f in ('T01_Review_KR/v1.2','T02-A_Review_KR','T02-B_Review_KR')],TB/'K2b/README.md',TB/'K2b/comparison.csv',TB/'validation/near_zero.csv',T1/'split.csv',T1/'verification/positions.csv',T1/'verification/layout_audit.csv',T1/'verification/packets.csv',OLD/'train/n25.json',OLD/'dev/catalog.json']
    reference={p.relative_to(ROOT).as_posix():hashfile(p) for p in docs}
    need(hashfile(OLD/'train/n25.json')==obj(T1/'config.json')['n25_sha256'],'T01 pin')
    (D/'checklist_before.txt').write_bytes(TODO.read_bytes())
    train=read(T1/'split.csv')
    dev=sorted(obj(OLD/'dev/catalog.json').values(),key=lambda x:x['tag'])
    need(len(train)==25 and len(dev)==30 and sum(int(t['scale'][1:])<=3 for t in dev)==18,'cohort')
    for k in ('parent','geometry_id','project_id'):need(len({a[k] for a in train+dev})==55,k)
    old=read(T1/'verification/positions.csv')
    need(len(old)==75,'exclusions')
    table('exclude.csv',old)
    layouts={r['tag']:r['registered'] for r in read(T1/'verification/layout_audit.csv')}
    selftest={r['key'][:-2]:r for r in read(T1/'verification/packets.csv') if r['key'].endswith('/H')}
    split=[];points=[];timing=[];zeros=[];pins={}
    for s,r in enumerate(train+dev):
        g=f'{s:02}';tag=r['tag'];source=OLD/r['role']/tag/'main_x.npz';t=time.perf_counter()
        need(r['role']==('train' if s<25 else 'dev') and hashfile(source)==r['inputs_sha'],tag)
        with np.load(source,allow_pickle=False) as z:
            x={k:z[k] for k in 'xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa density_kg_m3 length_m ball_mass_kg other_mass_kg gravity_m_s2'.split()}
            x['force']=np.stack([z['H__direct_combo__C06_F'],z['H__basis__W+X_F']])
        need(np.array_equal(np.sort(np.r_[x['fixed'],x['free']]),np.arange(x['xyz_m'].size)),tag)
        x['pick']=fps(x);ns=x['node_ids'][x['pick']]
        need(len(set(x['member_ids']))==len(x['connectivity']) and len(set(x['node_ids']))==len(x['xyz_m']),tag)
        if s<25:
            need('|'.join(ns)==layouts[tag],tag+' layout')
            v=selftest[tag];f=T1/'visible/observations'/(v['token']+'.json')
            need(sha(f.read_bytes().strip())==v['packet_sha256'],'T01 health sha')
            readings=obj(f)['readings']
            need([q['load'] for q in readings]==['C06','W+X'] and all(q['current']==q['baseline'] and q['nodes']==ns.tolist() and all(q['baseline_valid']) and all(q['is_valid']) and q['unit']=='mm' and q['axis']=='Z' for q in readings),'zero test')
            zz=[q for q in old if q['tag']==tag]
            need(len(zz)==3 and len(set(q['role'] for q in zz))==3,tag)
            for q in zz:
                j=x['member_ids'].tolist().index(q['member'])
                need(set(x['node_ids'][x['connectivity'][j]])=={q['node_i'],q['node_j']} and q['parent']==r['parent'] and q['role']==x['member_role'][j],q)
            zeros.append(dict(g=g,tag=tag,packet=v['packet_sha256'],channels=2*len(ns),zero=1,used=0))
        read_ms=ms(t)
        for prefix in (['','alt_','unseen_'] if s<25 else ['']):
            alt=x['free'][x['free']%3==0]
            fixed=x['fixed'] if not prefix else np.sort(np.r_[x['fixed'],alt[0 if prefix=='alt_' else -1]])
            x[prefix+'fixed']=fixed
            t=time.perf_counter();fe=FE(x,fixed);first=ms(t)
            t=time.perf_counter();T,rho=fe.templates();prep=ms(t)
            x[prefix+'base']=fe.base;x[prefix+'T']=T;x[prefix+'rho']=rho
            if not prefix:x.update(N=fe.N,sigma=fe.sigma)
            timing.append(dict(g=g,option=prefix or 'nominal',read_ms=read_ms if not prefix else 0.,solve_N_ms=first,template_ms=prep,max_balance=fe.balance,max_rho=rho.max(),min_denom=1-.8*rho.max()))
        if tag in ('dev_C2_S1_01','dev_F1_S1_01'):
            need(ns.tolist()==('9 98 93 62 32 80 75 66' if 'C2' in tag else '2 69 28 43 91 6 65 48 22 109 11 67').split(),tag)
        k='registry/'+g+'.npz';save(k,**x);pins[k]=hashfile(k)
        split.append(dict(g=g,**{a:r[a] for a in ('tag','parent','project_id','geometry_id','family','scale','role','inputs_sha')},fold=(s if s<25 else s-25)%3,design=int(tag in ('dev_C2_S1_01','dev_F1_S1_01')),members=len(x['rho']),free_z=sum(x['free']%3==2),p=len(ns),sigma_C06=x['sigma'][0],sigma_WX=x['sigma'][1],loads='C06|W+X',seed=11))
        for j,n in enumerate(ns):points.append(dict(g=g,rank=j+1,node=n,slot=x['pick'][j],dof=3*x['pick'][j]+2,axis='Z',unit='mm'))
        print(g,tag,len(ns),flush=True)
    table('split.csv',split);table('layout.csv',points);table('preparation.csv',timing);table('zero_selftest.csv',zeros)
    blind=[row for row in read(TB/'validation/near_zero.csv') if float(row['d']) in (.1,.25)]
    need(len(blind)==36,'blind keys')
    table('private/blind_keys.csv',[dict(member=r['member'],d=r['d']) for r in blind])
    dump('config.json',dict(version='T03-A.1',created=now(),checklist='v1.7',references=reference,source=hashfile('create.py'),plan=hashfile('plan.md'),split=hashfile('split.csv'),registry=pins,seed=11,loads=['C06','W+X'],mechanism='M',rates=[.1,.25],strong_dev=[.5,.8],domain=[0,.8],max_steps=100,noise='main, fixed dev',folds=3,fit_health=8,hold_health=4,dev_health=12,dev_pairs=4))
    return dict(graphs=len(split),points=len(points),selftest=len(zeros))

def generate():
    need(not (D/'pins.json').exists(),'generation exists')
    cfg=obj('config.json');bind=cfg['registry'].copy()
    need(hashfile('split.csv')==cfg['split'] and hashfile('plan.md')==cfg['plan'],'registration')
    old=read('exclude.csv')
    allrows=[];selected=[];pairs=[];direct=[];assign=[]
    for r in read('split.csv'):
        g=r['g'];tag=r['tag'];train=r['role']=='train';fn='registry/'+g+'.npz'
        need(hashfile(fn)==bind[fn],fn);x=load(fn);m=len(x['rho']);p=len(x['pick']);names=x['member_ids']
        f=FE(x,x['fixed'])
        excluded={q['member'] for q in old if q['tag']==tag}
        need(len(excluded)==(3 if train else 0),'prior')
        sample=rng(g,1);amp=rng(g,2)
        pool={'fit':[],'held':[]} if train else {'dev':[]}
        records=[];obs=[];memo={}
        for fold in range(3):
            assign.append(dict(g=g,parent=r['parent'],iteration=fold,role='fit+same_graph_hold' if train else ('evaluate','calibrate_healthy','unused_selection')[(int(r['fold'])-fold)%3],fold=r['fold']))
        def make(part,kind,i=-1,d=0.,j=-1,e=0.,link='',effect='none',clean=False):
            token=len(records)
            if not link:link=kind+'-'+str(i)+'-'+str(j) if i>=0 else 'h-'+str(token)
            if link not in memo:
                index=len(memo)
                memo[link]=(index,rng(g,100+index).standard_normal((2,p,2)))
            key,z=memo[link]
            if clean:z=np.zeros_like(z)
            prefix=('alt_' if part=='fit' else 'unseen_') if effect=='support' else ''
            y=x[prefix+'base'].copy()
            if i>=0 and j<0:y+=x[prefix+'T'][i]*d/(1-d*x[prefix+'rho'][i])
            if j>=0:y=f.direct([i,j],[d,e])
            if effect=='none' and i>=0 and j<0:
                ref=f.direct([i],[d])
                err=np.linalg.norm(y-ref,axis=0)
                need(np.all(err<1e-8+1e-6*np.linalg.norm(ref-x['base'],axis=0)),(tag,i,d,err))
                direct.append(dict(g=g,idx=token,member=names[i],rate=d,max_error_mm=err.max()))
                y=ref
            inv=1 if key%2==0 else -1
            if effect=='load':y*=1+np.array([inv,-inv])*.05
            if effect=='drift':y+=np.array([inv,-inv])*2*x['sigma']
            for noise in (['clean'] if clean else ['main'] if train else ['main','fixed']):
                sigma=np.full(2,.01) if noise=='fixed' else x['sigma']
                b=x['base']+z[0]*sigma;c=y+z[1]*sigma
                group=g+'-'+part+'-'+str(key)
                sobj=dict(g=g,tag=tag,parent=r['parent'],fold=r['fold'],pool=part,kind=kind,effect=effect,
                    i=i,member=names[i] if i>=0 else '',role=x['member_role'][i] if i>=0 else '',d=d,
                    j=j,member2=names[j] if j>=0 else '',d2=e,noise=noise,group=group,stream=100+key,
                    baseline_id=sha(b.tobytes()),innovation_id=sha(z.tobytes()),source=link,
                    load_or_drift_sign=inv if effect in ('load','drift') else 0,support=prefix,unit='mm',loads='C06|W+X')
                records.append(sobj);obs.append((b,c,sigma))
        for role in roles:
            choices=np.flatnonzero((x['member_role']==role)&~np.isin(names,list(excluded)))
            for k,i in enumerate(sample.choice(choices,10 if train else 2,replace=False)):
                part=('fit' if k<8 else 'held') if train else 'dev'
                pool[part].append(i)
                third=float(amp.uniform(.01,.40)) if train else None
                selected.append(dict(g=g,pool=part,role=role,i=i,member=names[i],endpoint_a=x['node_ids'][x['connectivity'][i,0]],endpoint_b=x['node_ids'][x['connectivity'][i,1]],continuous=third))
                for d in ([.1,.25,third] if train else [.1,.25,.5,.8]):make(part,'single',i,d)
        center=x['xyz_m'][x['connectivity']].mean(1)
        for part,bank in pool.items():
            for a in range({'fit':8,'held':4,'dev':12}[part]):make(part,'healthy')
            candidates=sorted((np.linalg.norm(center[i]-center[j]),i,j) for i,j in combinations(sorted(bank),2))
            for a in range(8 if part=='fit' else 4):
                dist,i,j=candidates.pop(0 if a%2==0 else -1)
                d,e=[(.25,.1),(.1,.25),(.25,.25),(.1,.1)][a%4]
                pairs.append(dict(g=g,pool=part,member=names[i],member2=names[j],distance=dist,stratum='near' if a%2==0 else 'far',d=d,d2=e))
                make(part,'pair',i,d,j,e)
        if train:
            for part in pool:
                healthy=[q for q in records if q['pool']==part and q['kind']=='healthy'][:2]
                singles=[q for q in records if q['pool']==part and q['kind']=='single' and q['d'] in (.10,.25)]
                subset=[singles[a] for a in (0,3,len(singles)//2,-1)]
                for q in healthy+subset:
                    for mode in ('load','support','drift'):make(part,'bias',q['i'],q['d'],link=q['source'],effect=mode)
            high=sorted(pool['fit'],key=lambda i:-np.linalg.norm(x['T'][i]/x['sigma'])/(4-x['rho'][i]))
            T=(x['T']/x['sigma']).reshape(m,-1)
            for i in high:
                y=T[i]/(4-x['rho'][i]);coef=(T@y)/np.maximum((T*T).sum(1),1e-30)
                residual=np.linalg.norm(y-T*coef.clip(0,1/(1.25-x['rho']))[:,None],axis=1)
                if np.partition(residual,1)[1]>1e-5:break
            else:raise ValueError('no separable positive '+g)
            make('fit','clean',i,.25,clean=True)
        if tag=='dev_F1_S1_01':
            for q in read('private/blind_keys.csv'):
                make('dev','blind',names.tolist().index(q['member']),float(q['d']),clean=True)
        order=rng(g,3).permutation(len(obs))
        b,c,s=[np.stack([obs[k][a] for k in order]) for a in range(3)]
        z=dict(baseline=b,current=c,sigma=s,base_valid=np.ones_like(b,bool),current_valid=np.ones_like(c,bool))
        batch=[records[k] for k in order]
        for j,q in enumerate(batch):q.update(row=j)
        allrows.extend(batch)
        file='visible/'+g+'.npz';save('private/raw/'+file,**z);bind[file]=hashfile('private/raw/'+file)
        if train:
            take=[ix for ix,v in enumerate(batch) if v['pool']=='fit' and v['kind'] in ('healthy','single')]
            clean=[ix for ix,v in enumerate(batch) if v['kind']=='clean']
            need(len(take)==80 and len(clean)==1,'fit')
            y={k:a[take+clean] for k,a in z.items()}
            for head,subset in [('',take),('clean_',clean)]:
                y[head+'ix']=np.arange(len(subset))+(80 if head else 0)
                for field in ('i','d'):y[head+field]=np.array([batch[j][field] for j in subset])
            file='fit/'+g+'.npz';save('private/raw/'+file,**y);bind[file]=hashfile('private/raw/'+file)
        print(g,len(batch),flush=True)
    for name,rows in [('private/cases',allrows),('private/selected',selected),('private/pairs',pairs),('private/direct',direct),('folds',assign)]:
        table(name+'.csv',rows)
    dump('pins.json',bind)
    return dict(rows=len(allrows),direct=len(direct),pair=len(pairs),selected=len(selected),pins=hashfile('pins.json'))
