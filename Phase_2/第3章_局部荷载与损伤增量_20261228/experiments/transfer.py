"""Geometry-agnostic low-frequency subspace on existing structures. Exploratory."""
from bridge import *
from graph_filter import cycles,load_bank,GraphFilter
from enrich import lowband,joint_check,total_bounds
from main_load import inputs
def variants(part):
    if part in ('transfer','all'):
        for r in read(INPUT/'topology/index.csv'):
            x=load(INPUT/'topology'/(r['case']+'.npz'),r['sha'])
            group='box' if r['family']=='T' else 'grid'
            yield group+'_'+r['side'],r['case'],x,list(x['keys'])
        for r in read(DEVROOT/'index.csv'):
            if r['loads']=='54':continue
            x=load(DEVROOT/r['file'],r['sha']);name=Path(r['file']).stem
            yield name.split('_')[-1],name,x,[k+'_'+s for k,s in zip(x['keys'],x['phase'])]
        for g in list(BR)[30:]:
            x=bridge(g)
            yield 'triangle',g,x,list(x['keys'])
        c=parse(INPUT/'mst625.json')
        yield 'MST625','mst625',c.actual(),c.names
    if part in ('original','all'):
        for t in TAGS:
            x,F,keys=inputs(t,INPUT/'complex')
            yield 'orig_'+meta(t)['cohort'],t,dict(x,F=F[:66]),keys[:66]
def run(out,part,fit):
    assert_fresh(out);start=clock()
    co=load_bank(fit)[24]
    perf=[];rows=[];fail=[];checks=[]
    for fam,t,x,keys in variants(part):
        F=x['F'];n,m,nf=shape(x)
        tag=dict(group=fam,model=t,nodes=n,bars=m,nfree=nf)
        y,sy=exact(x,F,True)
        eig,mu,dd=lower_bound(sy[3])
        t0=clock()
        basic=GraphFilter(x,'none',sy[:4])
        try:
            op,h=lowband(basic,.04,.25)
        except (sp.linalg.ArpackNoConvergence,ValueError,np.linalg.LinAlgError) as e:
            fail.append(dict(**tag,loads=len(F),msg=str(e)))
            print(t,'failed',str(e),flush=True);continue
        secs=clock()-t0
        perf.append(dict(**tag,**h,seconds=secs,true_min=eig,mu=mu))
        for method,o in [('bare',basic),('slow',op)]:
            for step,z in cycles(o,F,co,(1,2,4) if method=='slow' else (1,4)):
                b=total_bounds(x,sy,F,z,mu)
                pass0=joint_check(z,b).all(axis=1)
                a=numeric(y,z)
                assert not (pass0&(~a['joint'].astype(bool))).any()
                st={q+'_cap':v for q,v in zip('uNR',b)}
                for j,k in enumerate(keys):
                    rows.append(dict(**tag,key=k,slot=j,method=method,step=step,cert=int(pass0[j]),
                        **{v:a[v][j] for v in ['E','u','N','R','joint','u_r2','N_r2','R_r2']},
                        **{name:r[j] for name,r in st.items()}))
        if fam.startswith('orig'):
            from measures import envelope
            for key,r in envelope(x,y,z,tag):checks.append(key)
        if len(perf)%10==0 or fam.startswith('orig'):print(t,h['included'],round(clock()-start,2),flush=True)
    table(out/'scores.csv',rows);table(out/'models.csv',perf)
    if checks:table(out/'envelope.csv',checks)
    dump(out/'failures.json',fail)
    print('success cases',len(perf),'failures',len(fail),flush=True)
    provenance(out/'environment.json',[__file__,ENGINE/'enrich.py',fit])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--fit',type=Path,default=RES/'fit/filters.json')
    cli.add_argument('--part',default='all',choices=['original','transfer','all'])
    args=cli.parse_args();run(args.out,args.part,args.fit)

