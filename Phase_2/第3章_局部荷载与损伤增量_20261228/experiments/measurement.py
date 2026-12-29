"""Sensitivity of a station-by-station guarantee to the number of graph corrections."""
from bridge import *
from bounded import prepare,graph_states,conditional
from posterior import Channels
from known import compare,unbatch
def run(out,models):
    assert_fresh(out);start=clock()
    cfg=jread(RES/'bounded/bounded.json')
    allrows=[];head=[];blk=[]
    for g in models:
        x=bridge(g,True);F,keys,gamma=loading(x,g)
        S=stations(x,g);Y,sy=exact(x,F,True)
        op,setup=prepare(x,cfg['cut'],True,sy[:4]);_,mu,_=lower_bound(op.K)
        head.append(dict(**context(g),mu=mu,**setup))
        station=Channels(op,S,cfg['cut'],mu=mu)
        library={}
        for step,ic in graph_states(op,F,idxset(x,g),cfg['weights'],(1,2,4),WEIGHT if gamma.any() else None):
            library[step]=(ic,station.baseline(F,ic.Y),ErrorBound(x,F,*sy[:3],mu,ic.Y))
        assert len(library)==3
        for shape,slot,I,w in patterns(x,g):
            for level in LEVELS:
                d=level*w;df=np.outer(gamma,source(x,I,d))
                tag=metadata(x,g,shape,slot,I,w,level)
                truth=refactor_change(x,F,*sy[:3],Y,I,d,df)[0]
                info=dict(**tag,n=len(F))
                for step,(ic,base,raw) in library.items():
                    pred=ic.delta(I,d,gamma)
                    prior=raw.estimate(pred,I,d,df)[:3]
                    cert=station.change(base,I,d,df,pred)
                    globalb=cert.pop('global_bounds')
                    pr=compare(Y,truth,pred,S)
                    energy=norm(np.sqrt(op.k)[:,None]*(op.B@(pred[0]-truth[0]).T),axis=0)
                    by=station.row[:,None]*cert['energy']
                    loc=abs(pred[0][:,S].T-truth[0][:,S].T)
                    ratio=np.divide(loc,by,out=np.zeros_like(by),where=by>0)
                    pr.update(**cert,EKerr=energy,sensor_cap_um=cert['peak_m']*1.e6,
                              all_channels=np.full(len(F),len(S)),row_max_ratio=ratio.max(0),
                              row_misses=(loc>by).sum(0),energy_breach=(energy>cert['energy']).astype(int))
                    for kind,u in [('old',prior),('new',globalb)]:
                        for k,b,c in zip('uNR',u,conditional(pred,u)):
                            pr[k+'_'+kind+'_cap']=b
                            pr[k+'_'+kind+'_relcap']=c
                    unbatch(allrows,pr,keys,dict(**tag,step=step),'bounded')
                    info['b'+str(step)]=max(pr['sensor_cap_um'])
                    info['a'+str(step)]=max(pr['sta_maxerr_um'])
                blk.append(info)
        print(g,len(allrows),round(clock()-start,2),flush=True)
    table(out/'structures.csv',head);table(out/'states.csv',allrows);table(out/'blocks.csv',blk)
    provenance(out/'environment.json',[__file__,ENGINE/'posterior.py',ENGINE/'stations.py',ENGINE/'bounded.py',RES/'bounded/bounded.json'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path);cli.add_argument('--models',nargs='+')
    a=cli.parse_args();run(a.out,a.models or BR)

