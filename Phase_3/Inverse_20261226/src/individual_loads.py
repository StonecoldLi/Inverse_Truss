"""Secondary, post-decision analysis of the three existing withheld load shapes."""
from bespoke import *
from loads import validation
from decision import scoregraph,fields
B=R/'newloads'
labels=['none','broad','strict']
def direct(M,s,z,res):
    def solve(a,d):
        k=M.k.copy()
        if a>0:k[a-1]*=1.-d
        return (lambda U:(U,k[:,None]*(s.B@U)))(splu((s.B.T@diags(k)@s.B).tocsc()).solve(s.F))
    Z=M.free%3==2
    u0,n0=solve(0,0);rr=[]
    for kind,q in [('false',z.H&z.o.strict),('correct',z.D&z.o.strict&(z.o.write==z.y.t+1)),('wrong',z.D&z.o.strict&(z.o.write!=z.y.t+1)),('defer',z.D&~z.o.strict)]:
        if not q.any():continue
        i=int(q.argmax());u,n=solve(z.y.t[i]+1,z.y.d[i])
        v,w=solve(z.o.write[i],z.o.dwrite[i]);mx=np.zeros(4)
        for j in range(3):
            a=s.S[j]
            for k,(p,f) in enumerate([(u0,n0),(v,w),(v,w) if z.o.strict[i] else (u0,n0)]):
                d=(np.maximum(-n[a,j],0)-np.maximum(-f[a,j],0)).clip(0)
                vals=[np.sqrt(np.mean((p[Z,j]-u[Z,j])**2))*1e6,np.sqrt(np.mean((f[a,j]-n[a,j])**2)),d.mean(),d.max()]
                mx=np.maximum(mx,np.abs(vals-res[i,k,j]))
        assert max(mx)<1.e-4,(M.g,kind,i,mx)
        rr.append(dict(g=M.g,kind=kind,token=int(z.y.token[i]),**dict(zip(fields,mx))))
    return rr
def go():
    check_selection()
    u=readj(R/'seal.json');verify(R/'actions','*.npz',u['actions']);verify(R/'truth','*.npz',readj(R/'submitted.json')['truth'])
    B.mkdir(exist_ok=False)
    dump(B/'start.json',dict(analysis=sha(__file__),plan=sha(DIR/'plans/18.md'),seal=sha(R/'seal.json'),loads=sha(DIR/'src/loads.py'),decision=sha(DIR/'src/decision.py'),hours=time.strftime('%FT%T%z')))
    stored={};graph=[];per=[];check=[];held=readt(OUT/'tables/held_loads.csv')
    stat={(int(v['g']),v['arm']):v for v in readt(R/'by_graph.csv')}
    tic=time.time()
    for f,g in each():
        M=model(g);s=validation(M);y=get(R/f'truth/{g}.npz');ix=y.st!=0
        assert all(a['sha']==tag(s.F[:,int(a['load'])-1]) for a in held if int(a['g'])==g)
        y=NS(**{k:v[ix] for k,v in vars(y).items()})
        for h in arms:
            a=get(R/f'actions/{h}_{g}.npz')
            o=NS(**{k:v[ix] for k,v in vars(a).items()});assert np.array_equal(y.token,o.token)
            z=NS(o=o,y=y,D=y.st==2,H=y.st==1);res,ef=scoregraph(M,s,z,np.zeros(len(y.st),bool),None)
            assert res.shape==(60000,4,3,4)
            if h=='C':check+=direct(M,s,z,res)
            dif=res[:,1,:,0]-res[:,0,:,0];good=(dif<-1.e-5).any(1);bad=(dif>1.e-5).any(1)
            row=dict(family=f,g=g,arm=h,array_sha=tag(res[:,:3]),nH=z.H.sum(),nD=z.D.sum())
            agg=np.stack([res[i,:3].mean(0) for i in [z.H,z.D]])
            stored[g,h]=agg
            for j,name in enumerate(labels):
                for k in [-1,0,1,2]:
                    p=agg[:,j].mean(1) if k<0 else agg[:,j,k]
                    per.append(dict(family=f,g=g,arm=h,method=name,load=k+1,**{f'{q}_{v}':p[i,jj] for i,q in enumerate(['health','damage']) for jj,v in enumerate(fields)}))
                if j==0:continue
                write=o.strict if j==2 else (o.write>0)
                correct=z.D&write&(o.write==y.t+1);wrong=z.D&write&~correct
                assert int(stat[g,h]['correct_strict' if j==2 else 'hits1'])==correct.sum()
                assert int(stat[g,h]['wrong_strict' if j==2 else 'wrong'])==wrong.sum()
                for k,v in dict(false=z.H&write,correct=correct,wrong=wrong,wrong_any_gain=wrong&good,wrong_flip=wrong&good&bad,wrong_conflict=wrong&good&(ef[:,1]>ef[:,0])).items():row[f'{name}_{k}']=int(v.sum())
            graph.append(row)
        assert np.array_equal(stored[g,'C'][:,0],stored[g,'V'][:,0]) and np.array_equal(stored[g,'S'][:,0],stored[g,'V'][:,0])
        print(f,g,'elapsed',round(time.time()-tic,1),flush=True)
    tab(B/'counts.csv',graph);tab(B/'graph_metrics.csv',per);tab(B/'direct.csv',check)
    risk=[];diff=[];ct=[]
    for family in [*orig,'grids','all']:
        gs=[g for f,g in each() if f==family or family=='all' or (family=='grids' and f!='truss')]
        for h in arms:
            x=[v for v in graph if v['g'] in gs and v['arm']==h]
            ct.append(dict(family=family,arm=h,**{k:sum(v[k] for v in x) for k in list(x[0])[4:]}))
        for prev in [0,.01,1]:
            x={h:np.array([(1-prev)*stored[g,h][0]+prev*stored[g,h][1] for g in gs]) for h in arms}
            for h in arms:
                for j,name in enumerate(labels):
                    for k in [-1,0,1,2]:
                        a=x[h][:,j].mean(1) if k==-1 else x[h][:,j,k]
                        risk.append(dict(family=family,arm=h,rate=prev,method=name,load=k+1,**dict(zip(fields,a.mean(0)))))
            for ha,ja,hb,jb in [('C',2,'C',1),('C',2,'C',0),('C',2,'S',2),('C',2,'V',2),('S',2,'V',2)]:
                a=(x[ha][:,ja]-x[hb][:,jb]).mean(1)
                for j,metric in enumerate(fields):
                    val,lo,hi=boot(a[:,j],619)
                    diff.append(dict(family=family,rate=prev,method=ha+'_'+labels[ja],base=hb+'_'+labels[jb],metric=metric,delta=val,lo=lo,hi=hi))
    tab(B/'risk.csv',risk);tab(B/'totals.csv',ct);tab(B/'contrasts.csv',diff)
    dump(B/'done.json',dict(start=sha(B/'start.json'),files=frozen(B,'*.csv'),audit=len(check)))
    print('complete',len(check),max(v['z_um'] for v in check),max(v['force_N'] for v in check))
if __name__=='__main__':go()
