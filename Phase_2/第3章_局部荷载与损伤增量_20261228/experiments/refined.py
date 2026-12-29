"""High-precision residual check after the G108 discrepancy, all selected states.
Run a single process or schedule disjoint --model selections then call --collect.
"""
from bridge import *
from refine import IterativeAccuracy
def runone(g,p,mpvals):
    t=clock();x=bridge(g,True);F,keys,gamma=loading(x,g)
    ic=Influence(x,F,idxset(x,g),weight=WEIGHT if gamma.any() else None)
    chk=IterativeAccuracy(ic)
    mu=float(next(r['mu'] for r in read(RES/'known/eigen.csv') if r['g']==g))
    cb=ErrorBound(x,F,ic.B,ic.Bc,ic.k,mu,ic.Y)
    S=stations(x,g)
    rows=[]
    for shp,slot,I,w in patterns(x,g):
        for lev in LEVELS:
            info=metadata(x,g,shp,slot,I,w,lev);d=w*lev
            df=np.outer(gamma,source(x,I,d))
            a=ic.delta(I,d,gamma)
            y,z,_=refactor_change(x,F,ic.B,ic.Bc,ic.k,ic.Y,I,d,df)
            hi,r0,rD=chk.delta(I,d,gamma,a,df)
            est=cb.estimate(a,I,d,df)
            m=max(d);D=(rD+m*r0)/(1.-m)
            bmax=cb.fac*(D+m*r0)
            for j,key in enumerate(keys):
                row=dict(**info,key=key,r0=r0[j],rD=rD[j],sta_maxdiff_um=max(abs(hi[0][j,S]-a[0][j,S]))*1.e6)
                for l,(q,ref,base,bb) in enumerate(zip('uNR',hi,ic.Y,[D/mu,bmax,cb.nc*bmax])):
                    size=norm(ref[j]);row[q+'_norm']=size;row[q+'_active']=int(size>max(norm(base[j])*1.e-9,LIMIT[l]))
                    row[q+'_b_refine']=bb[j];row[q+'_b_orig']=est[l][j]
                    for h,want in [('update',a[l][j]),('rebuilt',y[l][j]),('diff',z[l][j]-base[j])]:
                        e=norm(want-ref[j]);row[q+'_'+h+'_abs']=e
                        row[q+'_'+h+'_rel']=e/size if size>0 else None
                if g=='G108' and shp=='single' and lev==.25 and I[0]+1 in (29,30):
                    for mode in ('geometry','stored_coeff'):
                        v=np.array([float(r['delta_R_N']) for r in mpvals if r['mode']==mode and r['key']==key and int(r['member'])==I[0]+1])
                        row['mp60_'+mode]=norm(v-hi[2][j])/norm(v)
                rows.append(row)
    table(p/(g+'.csv'),rows)
    print(g,round(clock()-t,2),len(rows),flush=True)
def collect(out):
    rows=[r for g in BR for r in read(out/'models'/(g+'.csv'))]
    assert len(rows)==12750
    table(out/'checks.csv',rows)
    print('All',len(rows))
    for q in 'uNR':
        for h in ['update','rebuilt','diff']:
            a=[r for r in rows if int(r[q+'_active'])]
            v=col(a,q+'_'+h+'_rel')
            print(q,h,len(a),np.sum(v>1.e-7),max(v),max(col(rows,q+'_'+h+'_abs')))
        print('bound raw',np.sum(col(rows,q+'_update_abs')>col(rows,q+'_b_orig')))
    provenance(out/'environment.json',[__file__,ENGINE/'refine.py',ENGINE/'reanalysis.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--model',nargs='+',default=None)
    cli.add_argument('--collect',action='store_true')
    args=cli.parse_args();out=args.out;p=out/'models'
    if not args.collect:
        p.mkdir(parents=True,exist_ok=True)
        data=read(RES/'precision/components.csv')
        for g in (args.model if args.model else BR):
            assert g in BR and not (p/(g+'.csv')).exists()
            runone(g,p,data)
    if args.collect or not args.model:collect(out)
