"""Confirmation on a new stream for three fixed layouts per graph. See plans/17.md."""
from bespoke import *
def score_graph(pc,f,g):
    M=model(g);n=sum(independent['n'])
    token,st,t,d=roster(M,independent,independent['n'])
    np.savez(R/f'truth/{g}.npz',token=token,st=st,t=t,d=d)
    np.savez(R/f'keys/{g}.npz',token=token,cal=st==0)
    cfg=list(configs(M,g));union=np.unique(np.concatenate([c.rows for key,c,r in cfg]))
    records=[]
    for key,c,r in cfg:
        rg=rng(independent['key'],36,g)
        cols=np.searchsorted(union,c.rows)
        assert np.array_equal(union[cols],c.rows)
        def sim():
            for i in range(0,n,384):
                j=slice(i,i+384)
                noise=rg.standard_normal((len(t[j]),2,len(union)))[:,:,cols]
                yield signal(M,c,t[j],d[j])+noise.reshape(len(t[j]),-1)
        a,b=send(pc,M,c,sim())
        if key=='C':assert readj(R/f'pilot/{g}.json')['source']==b['template']
        assert len(a.score)==len(token)
        np.savez(R/f'scores/{key}_{g}.npz',token=token,**{k:getattr(a,k) for k in ('pre','score','lead','dhat','lo','hi')})
        records.append(dict(g=g,arm=key,r=r,n=n,mask=tag(c.rows),union=tag(union),**b))
    tab(R/f'check{g}.csv',records)
    return [c.cost for h,c,r in cfg]
def submit():
    check_selection()
    assert not any((R/'scores').glob('*.npz'))
    dump(R/'fixed.json',dict(selection=sha(R/'selected.json'),spec=sha(DIR/'plans/17.md'),code=sha(__file__),helper=sha(DIR/'src/bespoke.py'),plan=independent))
    run(score_graph)
    tab(R/'timing.csv',[row for f,g in each() for row in readt(R/f'check{g}.csv')])
    dump(R/'submitted.json',dict(fixed=sha(R/'fixed.json'),**{k:frozen(R/k,'*.npz') for k in ['keys','truth','scores']}))
def issue():
    z=readj(R/'submitted.json');u=readj(R/'fixed.json')
    assert sha(R/'fixed.json')==z['fixed'] and u['selection']==sha(R/'selected.json')
    for k in ('keys','scores'):verify(R/k,'*.npz',z[k])
    rows=[]
    for f,g in each():
        q=get(R/f'keys/{g}.npz')
        for key in arms:
            a=get(R/f'scores/{key}_{g}.npz');assert np.array_equal(q.token,a.token)
            cal=np.sort(a.score[q.cal]);assert len(cal)==40000
            b,w=cal[38399],cal[39799];assert b<w
            alarm=a.score>b;eligible=(a.lead>0)&(a.dhat>0)&alarm
            strict=eligible&(a.score>w);write=a.lead*eligible
            np.savez(R/f'actions/{key}_{g}.npz',token=q.token,alarm=alarm,issued=a.pre*alarm[:,None],write=write,dwrite=a.dhat*eligible,strict=strict)
            rows.append(dict(g=g,family=f,arm=key,threshold=b,write_threshold=w,n_cal=len(cal)))
    tab(R/'cuts.csv',rows)
    dump(R/'seal.json',dict(submission=sha(R/'submitted.json'),cuts=sha(R/'cuts.csv'),actions=frozen(R/'actions','*.npz')))
def grade():
    check_selection();z=readj(R/'seal.json')
    assert sha(R/'submitted.json')==z['submission'] and sha(R/'cuts.csv')==z['cuts']
    verify(R/'actions','*.npz',z['actions'])
    for k in ('truth','scores','keys'):verify(R/k,'*.npz',readj(R/'submitted.json')[k])
    cuts={(int(q['g']),q['arm']):q for q in readt(R/'cuts.csv')}
    rows=[];pairs=[];tail=.05/480
    for f,g in each():
        M=model(g)
        y=get(R/f'truth/{g}.npz')
        assert all(np.array_equal(a,b) for a,b in zip(roster(M,independent,independent['n']),(y.token,y.st,y.t,y.d)))
        H=y.st==1;D=y.st==2;tr=y.t+1;assert H.sum()==D.sum()==30000
        q=get(R/f'keys/{g}.npz');assert np.array_equal(q.cal,y.st==0)
        holds={}
        for h,c,r in configs(M,g):
            a=get(R/f'scores/{h}_{g}.npz');o=get(R/f'actions/{h}_{g}.npz')
            assert all(np.array_equal(x.token,y.token) for x in (q,a,o))
            b,w=np.sort(a.score[q.cal])[[38399,39799]]
            assert (b,w)==tuple(float(cuts[g,h][k]) for k in ['threshold','write_threshold'])
            assert np.array_equal(o.alarm,a.score>b) and np.array_equal(o.issued,a.pre*o.alarm[:,None])
            assert np.array_equal(o.write,a.lead*(o.alarm&(a.dhat>0)))
            assert np.array_equal(o.strict,(a.score>w)&(o.write>0)) and np.array_equal(o.dwrite,(o.write>0)*a.dhat)
            hit=D&o.alarm&np.any(o.issued==tr[:,None],1)
            z1=NS(a=a,o=o,y=y,H=H,D=D,hit=hit,pre=D&np.any(a.pre==tr[:,None],1),right=D&(o.write==tr),wrong=(o.write>0)&(o.write!=tr))
            z1.loss=np.where(z1.right,np.abs(y.d-o.dwrite),y.d+o.dwrite)
            raw=stats(z1);met=metrics(raw,tail);holds[h]=hit
            x,y0,z0=np.bincount(M.free[c.rows]%3,minlength=3);s=np.unique(M.free[c.rows]//3)
            assert len(s)==x+y0+z0==c.p and c.cost==4*r*c.p
            rows.append(dict(family=f,g=g,arm=h,r=r,stations=c.p,eligible=len(M.z),station_ratio=c.p/len(M.z),X=x,Y=y0,Z=z0,raw=c.cost,**raw,**met))
        for k,j in [('S','V'),('C','V'),('C','S')]:
            gain=(holds[k]&~holds[j]).sum();loss=(holds[j]&~holds[k]).sum()
            pairs.append(dict(g=g,family=f,arm=k,reference=j,nd=D.sum(),gain=gain,loss=loss,delta=(gain-loss)/D.sum()))
    su=[];contr=[]
    for f in [*orig,'all']:
        for h in arms:
            a=[q for q in rows if (q['family']==f or f=='all') and q['arm']==h]
            u=dict(family=f,arm=h,graphs=len(a))
            for k in ('nh','fa','nd','hits3','hits1','wrong','healthy_update','health_strict','correct_strict','wrong_strict','point','joint','X','Y','Z','raw'):
                if k in a[0]:u[k]=sum(q[k] for q in a)
            for k in ('r','stations','station_ratio','raw','alpha','R3','lo','ahi','l1','mae','ci_cov'):
                v=[q[k] for q in a]
                u.update({k+'_'+n:fn(v) for n,fn in [('mean',np.mean),('min',min),('max',max)]})
            su.append(u)
            print(f,h,u['point'],u['joint'],u['R3_mean'],u['raw_mean'],u['ahi_max'],u['lo_min'])
        for k,j in [('S','V'),('C','V'),('C','S')]:
            a=[q for q in pairs if (q['family']==f or f=='all') and q['arm']==k and q['reference']==j]
            delta,lo,hi=boot([q['delta'] for q in a],618)
            contr.append(dict(family=f,arm=k,reference=j,gain=sum(q['gain'] for q in a),loss=sum(q['loss'] for q in a),n=sum(q['nd'] for q in a),delta=delta,lo=lo,hi=hi))
    tab(R/'by_graph.csv',rows);tab(R/'summary.csv',su);tab(R/'paired_graph.csv',pairs);tab(R/'contrasts.csv',contr)
    dump(OUT/'audit/individual.json',dict(plans=sha(DIR/'plans/17.md'),selected=sha(R/'selected.json'),sealed=sha(R/'seal.json'),arm_cases=len(rows)*sum(independent['n']),groups=len(rows),recount=True,thresholds=True,replayed=True,full_denominator=True,tail=tail))
if __name__=='__main__':globals()[sys.argv[1]]()
