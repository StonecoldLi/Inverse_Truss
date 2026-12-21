"""Read-only checks on saved development results. No inference, optimization, or model selection."""
from mapdl_check import *
def ranks():
    rr=[]
    for t in dev.tags:
        x=dev.inputs(t);f=x['free']
        base=np.column_stack([x['H__basis__'+k+'_F'].ravel() for k in ['D','Lr','W+X','W-X','W+Y','W-Y','S_half','S_full']])
        comb=np.column_stack([x['H__reconstructed_combo__C%02d_F'%c].ravel() for c in range(1,31)])
        assert max(abs(comb[:,5]-base[:,0]-.75*base[:,1]-.45*base[:,2]))<1e-8
        assert rel(base[:,7],1.2*base[:,1])<1e-12 and rel(base[:,2]+base[:,3],base[:,4]+base[:,5])<1e-12
        r=dict(tag=t,family=t.split('_')[1])
        for name,a in zip(('base','comb','free'),(base,comb,comb[f])):
            a=a/norm(a,axis=0)
            s=np.linalg.svd(a,compute_uv=False)
            n=sum(s/s[0]>1e-10)
            r[name+'_rank']=int(n);r[name+'_tail']=s[n]/s[0];r[name+'_last']=s[n-1]/s[0]
        assert r['base_rank']==r['comb_rank']==r['free_rank']==(5 if r['family']=='F1' else 6)
        rr.append(r)
    writecsv(OUT/'load_ranks.csv',rr)
    print('load ranks',len(rr),max(a['free_tail'] for a in rr),min(a['free_last'] for a in rr))
def comparison():
    data=read(OUT/'totals.csv');d=read(OUT/'increments.csv')
    for q in ('u','N','rawN','R'):
        print(q,'totals',max(float(a[q+'_rel']) for a in data),'delta max rel',max(float(a[q+'_rel']) for a in d),'within',sum(float(a[q+'_ratio'])<=1 for a in d))
    eq=[];quant=[]
    for t in selected:
        x=dev.inputs(t);f=x['free'];c=x['fixed'];L,B=geom(x)
        P={}
        for a in data:
            if a['tag']!=t:continue
            folder=OUT/'jobs'/a['job'];s=a['step']
            u=np.loadtxt(folder/('u'+s+'.txt'))[:,1:].ravel()[f]
            N,N0=np.loadtxt(folder/('bar'+s+'.txt'))[:,1:].T
            R=np.loadtxt(folder/('rf'+s+'.txt'))[:,-1]
            P[a['case'],a['load']]=(u,N,R)
            assert len(c)==len(R)
            z=N0.astype(np.float32).astype(float)
            v=N.astype(np.float32).astype(float)
            quant.append(dict(tag=t,step=s,count=len(N0),abs_max=max(abs(N0-N)),matches_f32=sum(N0==z),matches_recovered_f32=sum(N0==v),offset=max(abs(N0-z)),diff_N_rel=rel(N0,N)))
        for j in '123':
            for q,r,h in zip(('u','N','R'),P['A'+j,'C06'],P['M'+j,'C06']):
                eq.append(dict(tag=t,role=j,channel=q,MA_absolute=norm(r-h),MA_relative=rel(r,h)))
    writecsv(OUT/'MA.csv',eq);writecsv(OUT/'SMISC_precision.csv',quant)
    print('MA',max(a['MA_relative'] for a in eq),'total', sum(a['count'] for a in quant),'matches f32',sum(a['matches_f32'] for a in quant),'from N',sum(a['matches_recovered_f32'] for a in quant),'offset',max(a['offset'] for a in quant))
    print('maximum archive error',max(float(a['archive_max']) for a in data if a['archive_max']),sum(bool(a['archive_max']) for a in data))
def completion():
    x=dev.inputs(target);f=x['free'];c=x['fixed'];L,B=geom(x)
    folder=OUT/'jobs/v02'
    _,steps=deck(target,x)
    ap={};py={}
    for n,mid,m,tag,i,d,key,F in steps:
        if key=='WX' or tag not in ('H','G3','G05','G25'):continue
        u=np.loadtxt(folder/('u'+n+'.txt'))[:,1:].ravel()[f]
        N=np.loadtxt(folder/('bar'+n+'.txt'))[:,1]
        R=np.loadtxt(folder/('rf'+n+'.txt'))[:,-1]
        ap[tag,key]={'u':u,'N':N,'R':R}
        py[tag,key]=solve(m,B,L,F)[0]
    support=[];hold=[]
    sample=read(P2/'stage_2/05/results/loop/scored/channels.csv')
    mask=lambda a,k:a[np.linspace(0,len(a)-1,k,dtype=int)]
    uz=mask(np.flatnonzero(f%3==2),16);nr=mask(np.arange(len(L)),16);rc=mask(np.arange(len(c)),4)
    def sparse(r):
        return np.concatenate([r['u'][uz]*1e3,r['N'][nr]*1.e-3,r['R'][rc]*1.e-3])
    for key,code in [('C06','A'),('P54','B')]:
        for tag,state in [('G05','start'),('G25','updated')]:
            for q in 'uNR':
                r,=[r for r in sample if r['method']=='FE' and r['load']==code and r['q']==q and r['stage']==state]
                truth=ap['G3',key][q];D=truth-ap['H',key][q]
                delta=ap[tag,key][q]-truth
                a=norm(delta);b=norm(D);e=rel(ap[tag,key][q],truth)
                assert abs(float(r['signal'])-b)<max(1.e-12,b*1.e-6)
                assert abs(float(r['relative'])-e)<1e-10
                hold.append(dict(load=key,case=tag,q=q,total_rel=e,signal=b,error=a,increment_error=a/b,strong=r['strong'],arch_total_rel=r['relative']))
        for j,k in enumerate(c):
            v=dict(load=key,node=x['node_ids'][k//3],component='XYZ'[k%3],index=int(j+1),in_update_mask=j in rc)
            for name,sol in [('APDL',ap),('FE',py)]:
                for tag in ('G05','G25','G3'):v[name+'_'+tag]=(sol[tag,key]['R']-sol['H',key]['R'])[j]
            support.append(v)
        print(key,[(tag,norm(sparse(ap[tag,key])-sparse(ap['G3',key]))) for tag in ('G05','G25')])
    writecsv(OUT/'support1035.csv',support);writecsv(OUT/'hold1035.csv',hold)
    z=[a for a in support if a['load']=='P54']
    print('support',max(z,key=lambda a:abs(a['APDL_G3'])), 'peak',max(abs(np.array([a['APDL_G3'] for a in z if a['component']=='Z']))))
    node_ids=x['node_ids']
    id,=np.where(x['member_ids']=='1035')[0];edge=x['connectivity'][id]
    meta=dict(nnode=len(node_ids),nrod=len(L),ndof=len(f),member_id=1035,edge=node_ids[edge].tolist(),length=L[id],area=x['area_m2'][id],
         xspan=np.ptp(x['xyz_m'][:,0]),yspan=np.ptp(x['xyz_m'][:,1]),uz=node_ids[f[uz]//3].tolist(),N=x['member_ids'][nr].tolist(),
         R=[str(node_ids[k//3])+'XYZ'[k%3] for k in c[rc]],d=dev.items[target]['states']['G3']['d'])
    print(meta)
    dump(OUT/'rod1035_info.json',meta)
if __name__=='__main__':
    comparison();completion();ranks()
