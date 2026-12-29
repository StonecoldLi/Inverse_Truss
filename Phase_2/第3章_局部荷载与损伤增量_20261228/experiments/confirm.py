"""One extra correction used to check the previous prediction. Wall times here
are inclusive diagnostic times in a working system. Do not infer a speedup."""
from bridge import *
from bounded import prepare,graph_states,conditional
from posterior import Channels
from known import compare,unbatch

def run(out,models):
    assert_fresh(out);start=clock()
    cfg=jread(RES/'bounded/bounded.json');stats=[];head=[]
    for g in models:
        x=bridge(g,True);F,keys,gamma=loading(x,g)
        S=stations(x,g);Y,sy=exact(x,F,True)
        op,setup=prepare(x,cfg['cut'],True,sy[:4]);_,mu,_=lower_bound(op.K)
        station=Channels(op,S,cfg['cut'],mu=mu)
        t=clock()
        items=graph_states(op,F,idxset(x,g),cfg['weights'],(4,5),WEIGHT if gamma.any() else None)
        j,first=next(items);p4=station.baseline(F,first.Y)
        mid=clock()
        k,second=next(items);p5=station.baseline(F,second.Y)
        t5=clock();ts4=ts5=0.
        assert j==4 and k==5
        for shape,slot,I,w in patterns(x,g):
            for level in LEVELS:
                d=level*w;df=np.outer(gamma,source(x,I,d))
                info=metadata(x,g,shape,slot,I,w,level)
                truth=refactor_change(x,F,*sy[:3],Y,I,d,df)[0]
                t0=clock()
                a=first.delta(I,d,gamma)
                arm4=station.change(p4,I,d,df,a)['global_bounds']
                t1=clock()
                b=second.delta(I,d,gamma)
                arm5=station.change(p5,I,d,df,b)['global_bounds']
                step=[norm(y-x,axis=1) for y,x in zip(b,a)]
                joint=[np.minimum(v,r+h) for v,r,h in zip(arm4,arm5,step)]
                relative=conditional(a,joint)
                t2=clock()
                ts4+=t1-t0;ts5+=t2-t1
                cmp=compare(Y,truth,a,S)
                rm5=conditional(b,arm5)
                for l,k0 in enumerate('uNR'):
                    cmp[k0+'_abs5']=norm(b[l]-truth[l],axis=1)
                    cmp[k0+'_cap4']=arm4[l];cmp[k0+'_cap5']=arm5[l]
                    cmp[k0+'_difference']=step[l];cmp[k0+'_cap']=joint[l]
                    cmp[k0+'_relative_cap']=relative[l];cmp[k0+'_relative5']=rm5[l]
                unbatch(stats,cmp,keys,info,'confirm4')
        head.append(dict(**context(g),batch_to4_s=mid-t,extra_cycle_s=t5-mid,state4_s=ts4,check5_s=ts5,
                         measured_extra_s=t5-mid+ts5))
        print(g,len(stats),round(clock()-start,2),flush=True)
    table(out/'states.csv',stats);table(out/'extra.csv',head)
    provenance(out/'environment.json',[__file__,ENGINE/'posterior.py',ENGINE/'bounded.py',RES/'bounded/bounded.json'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path);cli.add_argument('--models',nargs='+')
    a=cli.parse_args();run(a.out,a.models or BR)

