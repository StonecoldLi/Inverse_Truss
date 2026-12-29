"""Matched random probe checks, including the first (diagnostic) seed."""
from common import *
from main_load import inputs
from graph_filter import GraphFilter,cycles,load_bank
from enrich import extend_base,joint_check,total_bounds
from measures import envelope
from spectrum import cheb_weights
def run(out,fit):
    assert_fresh(out);start=clock()
    nets={s:weights('gnn',s) for s in SEEDS}
    co=load_bank(fit)[24];ctrl=np.array(jread(RES/'spectrum/chebyshev.json')['weights'])
    rows=[];details=[];base=[];fail=[]
    for t in TAGS:
        x,A,keys=inputs(t,INPUT/'complex')
        V=A[np.r_[42:46,54:66]]
        y,sy=exact(x,A[:78],True)
        mu=float(next(r['mu'] for r in read(RES/'known/eigen.csv') if r['tag']==t))
        loc=subset(y,np.r_[42:46,54:66])
        op=GraphFilter(x,sy=sy[:4])
        for sd in range(3118,3128):
            for model,net in [(0,None)]+(list(nets.items()) if sd<=3121 and t in LARGE else []):
                info=dict(**meta(t),probe=sd,model=model)
                try:aux=extend_base(op,seed=sd,net=net)
                except (ValueError,RuntimeError,la.LinAlgError) as e:
                    fail.append(dict(**info,error=str(e)));continue
                for i,z in cycles(aux,V,co,(1,2)):
                    a=numeric(loc,z);ok=joint_check(z,total_bounds(x,op.sy,V,z,mu)).all(axis=1)
                    for j,slot in enumerate(np.r_[42:46,54:66]):
                        rows.append(dict(**info,rank=aux.dim,step=i,slot=slot,key=keys[slot],
                                         E=a['E'][j],joint=a['joint'][j],u=a['u'][j],N=a['N'][j],R=a['R'][j],cert=int(ok[j])))
                if sd==3118 and not model:
                    for k,v in [('fit',co),('cheb',ctrl)]:
                        for i,z in cycles(aux,A[:78],v,(1,2,4)):
                            a=numeric(y,z);b=total_bounds(x,op.sy,A[:78],z,mu)
                            ok=joint_check(z,b).all(axis=1)
                            assert not np.any(ok & ~a['joint'].astype(bool))
                            for j in range(78):
                                details.append(dict(**info,filter=k,step=i,slot=j,key=keys[j],joint=a['joint'][j],
                                    u=a['u'][j],N=a['N'][j],R=a['R'][j],E=a['E'][j],cert=int(ok[j]),
                                    u_b=b[0][j],N_b=b[1][j],R_b=b[2][j],B_kN=pressure(y[1][j],z[1][j])[2][0]))
                            for entry,L in envelope(x,y,z,dict(**info,filter=k,step=i)):base.append(entry)
        print(t,len(rows),round(clock()-start,2),flush=True)
    for name,r in [('probes',rows),('full',details),('envelope',base)]:table(out/(name+'.csv'),r)
    dump(out/'failures.json',fail)
    provenance(out/'environment.json',[__file__,ENGINE/'enrich.py',fit])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--fit',type=Path,default=RES/'fit/filters.json')
    a=cli.parse_args();run(a.out,a.fit)

