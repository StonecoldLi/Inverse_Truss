"""A posteriori checks and envelope intervals. Use the prediction before opening references."""
from bridge import *
from main_load import inputs
from bounded import prepare,joint_check,total_bounds
from graph_filter import cycles
from query import energy_caps
from measures import numeric
def audit_interval(x,Y,N,beta):
    """True control is a single strict choice or else a recheck. Sign absence checked independently."""
    k=x['E_Pa']*x['area_m2']/x['length_m']
    cap=beta[:,None]*np.sqrt(k)
    extra=np.maximum(1.e-6,1e-10*abs(N).max(axis=0))
    bound=cap+extra
    for s,sense in [(1,'T'),(-1,'C')]:
        V=s*N;lower=V-bound;upper=V+bound
        pred=V.argmax(axis=0);j=np.arange(len(k))
        high=upper.max(axis=0);compete=upper.copy();compete[pred,j]=-np.inf
        strict=(lower[pred,j]>0)&(lower[pred,j]>compete.max(axis=0))
        absent=high<0
        T=s*Y
        pos=T.max(axis=0);best=T.argmax(axis=0)
        present=pos>0
        at=T[pred,j]
        hit=(V[pred,j]>0)&(at>=pos-np.maximum(1.e-6,1.e-8*abs(pos)))&present
        wrong=strict&~hit
        assert not (wrong.any() or (absent&present).any())
        possible=(upper>=lower.max(axis=0))&(upper>0)
        exclude=(possible[best,j]==0)&present
        assert not exclude.any()
        yield dict(sign=sense,bars=len(k),present=int(sum(present)),absent=int(sum(~present)),strict=int(sum(strict)),
               absent_verified=int(sum(absent)),review=int(sum(~(strict|absent))),undecided_present=int(sum(present&~strict)),
               losers=int(sum(present&~hit)),unflagged=int(sum(wrong)),possible_pairs=int(possible.sum()),
               candidates_mean=possible[:,present].sum()/sum(present),bmax=float(bound.max()))
def run(out,fit):
    assert_fresh(out);start=clock();states=[];load=[];env=[];summ=[];peaks=[];lines=[]
    co=jread(fit)['weights'];cc=parse(INPUT/'dev_C1_S5_02.json').C
    tags={v['tag']:k for k,v in BR.items()}
    for t in TAGS:
        x,F,keys=inputs(t,INPUT/'complex');g=tags[t]
        # Projected Krylov eigencheck on this actual realization, numerical not interval arithmetic.
        op,lev=prepare(x,verify=True)
        est,mu,p=lower_bound(op.K)
        sy=op.sy;f=x['free'];c=x['fixed']
        y=exact(x,F)
        for step,v in cycles(op,F,co,(1,2,4)):
            head=dict(**meta(t),g=g,step=step)
            e=.005**step
            rcap=total_bounds(x,sy,F,v,mu)
            ecap=energy_caps(op,v,mu,e)
            both=[np.minimum(a,b) for a,b in zip(rcap,ecap)]
            cr=joint_check(v,rcap).all(axis=1);ce=joint_check(v,ecap).all(axis=1)
            cb=joint_check(v,both).all(axis=1)
            a=numeric(y,v);ok=a['joint'].astype(bool)
            assert np.all(ok[cb])
            for i in range(78):
                r=dict(**head,slot=i,key=keys[i],actual=int(ok[i]),res=int(cr[i]),energy=int(ce[i]),either=int(cb[i]))
                for nm,T,P,bb in zip('uNR',y,v,both):
                    er=norm(P[i]-T[i])
                    r[nm+'_abs']=er;r[nm+'_cap']=bb[i]
                load.append(r)
            beta=both[0][:30]*np.sqrt(mu)
            for rec in audit_interval(x,y[1][:30],v[1][:30],beta):env.append(dict(**head,**rec))
            # Preserve the predicted combination, actual response there, and the true extremum.
            vv=v[1][:30];true=y[1][:30]
            if g in ('G26','G34','G49','G54'):
                for mid in {'G26':[21,303],'G34':[1336,1266],'G49':[911,961],'G54':[854]}[g]:
                    idx=mid-1
                    for i in range(30):peaks.append(dict(**head,member=mid,key=keys[i],N_N=vv[i,idx],truth_N=true[i,idx],cap_N=beta[i]*np.sqrt(op.k[idx])))
            mix=combine(cc,[h[78:86] for h in v]);b=numeric(subset(y,slice(30)),mix)
            r=dict(**head,via_E=b['E'].mean(),via_ok=b['joint'].sum())
            for q,h,l,ref in zip('uNR',v,mix,y):
                r[q+'_lin']=float(norm(h[:30]-l)/max(norm(ref[:30]),1.e-12))
                r[q+'_dif']=float(norm(h[66:78]-h[5]-h[54:66])/max(norm(ref[54:66]),1.e-12))
                r[q+'_drel']=relative(h[66:78]-h[5],ref[54:66])
            q=F[:30,f]@v[0][:30].T
            r['reciprocal']=relative(q,q.T)
            r['equil']=norm((op.B.T@v[1][:30].T).T-F[:30,f])/norm(F[:30,f])
            r['comp']=relative(v[1][:30],(op.B@v[0][:30].T).T*op.k)
            r['workmin']=min(q.diagonal())
            lines.append(r)
            du=minus([t[66:78] for t in v],[t[5] for t in v])
            dn=numeric(subset(y,slice(54,66)),du)
            for name,rng in [('background',range(66,78)),('isolated',range(54,66)),('original',range(42,46)),('new_and_old',list(range(42,46))+list(range(54,66)))]:
                summ.append(dict(**head,scenario=name,E=a['E'][rng].mean(),maxE=a['E'][rng].max(),ok=int(a['joint'][rng].sum())))
            summ.append(dict(**head,scenario='difference',E=dn['E'].mean(),maxE=dn['E'].max(),ok=int(dn['joint'].sum())))
        print(t,round(clock()-start,2),flush=True)
    for name,rs in [('interval',env),('post',load),('selected',peaks),('linearity',lines),('increment',summ)]:table(out/(name+'.csv'),rs)
    provenance(out/'environment.json',[__file__,fit,ENGINE/'bounded.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--fit',type=Path,default=RES/'bounded/bounded.json')
    a=cli.parse_args();run(a.out,a.fit)

