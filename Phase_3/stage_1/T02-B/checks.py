"""End-to-end evidence, never consumed by candidate inference."""
from score import *
from scipy.linalg import solve
from zipfile import ZipFile
from collections import Counter
def blind(x,ds):
    # Second assembly from endpoint coordinates. Use dense direct solves, without rho.
    f=x['free'];ij=x['connectivity'];xyz=x['xyz_m'];p=psize(x)
    K=np.zeros((xyz.size,xyz.size));blocks=[]
    for j,(a,b) in enumerate(ij):
        axis=xyz[b]-xyz[a];length=np.linalg.norm(axis);axis/=length
        k=np.outer(axis,axis)*(x['area_m2'][j]*x['E_Pa'][j]/length)
        el=np.block([[k,-k],[-k,k]])
        dof=np.r_[3*a:3*a+3,3*b:3*b+3];ix=np.ix_(dof,dof)
        K[ix]+=el;blocks.append((ix,el))
    def simulate(k):
        u=solve(k[np.ix_(f,f)],x['force'][:2].reshape(2,-1).T[f],assume_a='pos')
        return u[[list(f).index(3*i+2) for i in x['pick']]]*1e3
    base=simulate(K);scale=np.sqrt(2)*x['sigma'][:2]
    report=[]
    for row in ds.itertuples():
        i=list(x['member_ids']).index(str(row.member))
        q=K.copy();ix,el=blocks[i];q[ix]-=row.d*el
        diff=(simulate(q)-base)/scale
        signal=np.linalg.norm(diff,axis=1)
        report.append(dict(member=row.member,d=row.d,role=row.role,rho=x['rho'][i],dense_sparse=np.linalg.norm(diff[:p]),dense_full=np.linalg.norm(diff),
          D0_sparse=row.D0,peak_node=x['node_ids'][x['pick'][np.argmax(signal)]],outside_peak=signal[p:].max()))
    need(len(report)==72 and all(r['dense_sparse']<1e-7 and r['dense_full']>1e-7 and r['role']=='upper_chord' for r in report),'blind confirmation')
    table('validation/near_zero.csv',report)
    return max(r['dense_sparse'] for r in report)
def errors(g,x):
    p=psize(x);pick=x['pick'][:p]
    t=x['T'][:,:p,:2]/(np.sqrt(2)*x['sigma'][:2])
    rho=x['rho'][:,None,None];rows=[]
    for method,src in [('D0','proxy0a'),('B11','proxy11')]:
        y=data(src+'/'+g+'.npz')
        for rate in (.05,.1,.25,.5,.8):
            d=rate
            if d==.05:
                P=y['grad'][:,pick,:]
                A=t/(1-d*rho)**2
            else:
                j=int(10*d)
                P=y['delta'][j][:,pick,:]
                if rate==.25:P=.5*(P+y['delta'][j+1][:,pick,:])
                A=t*d/(1-d*rho)
            P=P/(np.sqrt(2)*x['sigma'][:2]);norm=lambda z:np.linalg.norm(z,axis=(1,2))
            a=norm(A);q=norm(P);gap=norm(P-A);active=(a>1e-7)&(q>1e-7)
            cos=(P*A).sum((1,2))[active]/a[active]/q[active]
            rows.append(dict(graph=g,method=method,quantity='derivative' if d==.05 else 'change',d=d,n=len(a),
                near_zero=int((a<=1e-7).sum()),both_nonzero=int(active.sum()),negative=int((cos<0).sum()),median_cos=np.median(cos),
                median_norm_ratio=np.median(q[active]/a[active]),median_error=np.median(gap),max_error=max(gap)))
    return rows
def main():
    sub=obj('submitted/index.json');checked=obj('validation/holdout_open.json')
    need(sub['submitted']<checked['verified_before_open'] and checked['index_sha']==hashfile('submitted/index.json'),'order')
    need(len(frozen())==136,'frozen')
    need(obj('validation/replay.json')['failed']==0,'renumbered')
    cal=obj('submitted/calibration.json')
    results=[];actions_check=[];allerr=[]
    def log(k,n):results.append(dict(check=k,n=n,passed=n))
    for g in G:
        x=trusted(g);m=len(x['member_ids']);allerr+=errors(g,x)
        for key in names(g):
            ns,n=spec(key,x);y=data('private/'+key+'.npz')
            Z=receive(key,x);true=y['i']>=0
            if key.endswith('_cal'):need(not true.any() and len(true)==512,'cal rows')
            elif ns!='none':need(true.sum()==m*16 and (~true).sum()==512,'eval rows')
            if ns!='none':
                other=key.replace(ns,('fixed' if ns=='main' else 'main'))
                alt=data('private/'+other+'.npz')
                need(all(np.array_equal(y[k],alt[k]) for k in y),'paired labels')
                if ns=='main':
                    std=[]
                    for w in (key,other):
                        v=data('visible/'+w+'.npz')
                        ref=data('private/'+g+'.npz')['responses'][y['ix'],:n,:2]
                        zz=np.stack([(v['baseline']-x['base'][:n,:2])/v['sigma'],(v['current']-ref)/v['sigma']],1)
                        std.append(zz)
                    need(np.max(abs(std[0]-std[1]))<1e-9,'noise')
                    if key.endswith('_eval'):
                        block=std[0][true];order=np.lexsort((y['rep'][true],y['i'][true],y['d'][true]))
                        need(np.max(np.ptp(block[order].reshape(4,m*4,-1),axis=0))<1e-9,'common innovations')
                    log('paired_innovations_'+key,len(Z))
                act=data('requests/'+key+'.npz')['action']
                for k,a in enumerate(POL):
                    v=data('visible/'+key+'_'+a+'.npz')
                    sel=v['ix'];need(np.array_equal(act[sel,k],v['action']) and np.all(v['base_valid']&v['current_valid']),'returned')
                    need(np.array_equal(data('submitted/'+key+'_'+a+'.npz')['action'],act[:,k]),'receipt')
                    actions_check.append(dict(key=key,method=a,n=len(act),triggered=len(sel),base=len(v['baseline']),current=len(v['current'])))
                for name in METHODS+POL:
                    v=data('submitted/'+key+'_'+name+'.npz')
                    value=cal[g+'_'+ns+'_'+name]
                    if key.endswith('_cal'):need(np.sort(v['score'])[487]==value,'threshold rank')
                    need(np.array_equal((v['score']>value)&(v['gap']>1e-7+1e-10*v['d0']),v['alarm']),'alarm')
            if n==psize(x):
                for model in ['D0','B11']:
                    a,b=[data('submitted/'+key+'_'+method+'.npz')['screen'] for method in ('A10_'+model,model+'10')]
                    need(np.array_equal((a>=0).sum(1),(b>=0).sum(1)) and a.shape==b.shape==(len(Z),10),'paired budget')
                    log('paired_cap_'+key+'_'+model,len(Z))
    table('validation/paired_actions.csv',actions_check);table('analysis/proxy_error.csv',allerr)
    ds=pd.read_csv(D/'analysis/distances.csv')
    need(len(ds)==12288 and not ds.duplicated(['graph','noise','member','d','points']).any(),'distance rows')
    pred=pd.read_csv(D/'cases.csv',dtype={'member':str,'best':str,'top':str},low_memory=False,float_precision='round_trip')
    need(len(pred)==409636 and not pred.duplicated(['graph','noise','points','method','row']).any(),'keys')
    need((pred.top_hit>=pred.hit).all() and (pred.top_n<=3).all() and (pred.top_hit<=pred.alarm).all() and not pred.failed.sum(),'decisions')
    need((pred.improved[pred.kept_healthy==1]==0).all(),'no gain for healthy')
    log('case_keys',len(pred))
    clean=pred[(pred.noise=='none')&(pred.method=='A')&(pred.scope.isin(['primary','strong']))].copy()
    clean['member']=clean.member.astype(int)
    clean=clean.merge(ds[ds.noise=='main'].drop(columns='noise'),on=['graph','points','member','d'],validate='one_to_one')
    need(len(clean)==6144 and ((clean.D0<=1e-7)==(clean.hit==0)).all(),'unique or healthy')
    blind_cases=ds[(ds.noise=='main')&(ds.near_zero==1)]
    need(len(blind_cases)==72 and (blind_cases.graph=='F1').all() and (blind_cases.points==12).all(),'F1')
    gap=blind(trusted('F1'),blind_cases)
    log('independent_F1_near_zero',72);log('noiseless_physics',6144)
    old=read(PRE/'cases.csv')
    prev={(r['member'],float(r['d'])):r for r in old if r['scope']=='main' or r['member']=='157' and r['scope']=='interpolation'}
    oldrows=[]
    for row in pred.query("graph=='C2' and points==72 and method=='A' and scope in ['primary','boundary']").itertuples():
        a=prev[(row.member,row.d)]
        need(row.alarm==int(a['alarm']) and row.best==a['first_group'] and set(row.top.split('|'))==set(a['top'].split('|')) and abs(row.estimate-float(a['estimate']))<1e-7,'K2a')
        oldrows.append(dict(prior=a['row'],row=row.row,member=row.member,d=row.d,top=row.top,top_n=row.top_n,estimate_gap=abs(row.estimate-float(a['estimate'])),passed=1))
    need(len(oldrows)==673 and sum(r['top_n']==2 for r in oldrows)==4,'boundary')
    table('validation/K2a.csv',oldrows)
    log('main_K2a',672);log('extra_boundary',1)
    for name in ['results','third_cross','by_role']:
        count=pd.read_csv(D/(name+'.csv')).n.sum();need(count==len(pred),'all denominators '+name);log(name,int(count))
    need(len(read('failures.csv'))==0,'failure ledger')
    for k,h in obj('proxy_pin.json').items():need(hashfile(k)==h,k)
    if 'previous' in sub:
        need(hashfile('history/first.zip')==obj('history/receipt.json')['zip_sha'],'archive')
        with ZipFile(D/'history/first.zip') as z:
            prev=z.read('submitted/index.json');need(sha(prev)==sub['previous'],'predecessor')
            old=json.loads(prev)
            keep={k:h for k,h in old['files'].items() if k.endswith('.npz') and not k.endswith('_pick.npz')}
            need(len(keep)==128 and all(hashfile(k)==h for k,h in keep.items()),'inherited')
            log('unchanged_batches',128)
            audit=[]
            for key in sub['action_changes']:
                f='submitted/'+key+'_pick.npz'
                import io
                prior=dict(np.load(io.BytesIO(z.read(f)),allow_pickle=False));curr=data(f)
                audit.append(dict(key=key,rows=len(curr['alarm']),changed_actions=int(np.sum(prior['action']!=curr['action'])),
                    changed_alarm=int(np.sum(prior['alarm']!=curr['alarm'])),changed_sets=int(np.sum(np.any(np.sort(prior['top'])!=np.sort(curr['top']),axis=1)))))
            table('validation/repair.csv',audit)
    table('validation/checks.csv',results)
    return dict(n_checks=len(results),independent_sparse_max=gap,submission=checked['index_sha'],sha=hashfile('checks.py'))
