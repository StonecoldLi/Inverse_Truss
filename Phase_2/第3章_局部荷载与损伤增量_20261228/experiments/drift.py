"""Known local action, deterministic magnitude drift. Measurement subspace check only."""
from bridge import *
def run(out):
    assert_fresh(out)
    orig=group(read(RES/'signals/members.csv'),'g')
    allrows=[];qa=[]
    for g in BR:
        x=bridge(g);s=stations(x,g);Y,sy=exact(x,return_lu=True)
        B,C,k,K,lu=sy;U=Y[0][:,s];q=U/norm(U,axis=1)[:,None]
        assert np.isfinite(q).all()
        ref=orig[g,];good=col(ref,'p35_XYZ_2')
        def projected(y):return y-((y*q).sum(-1))[:,:,None]*q
        err=err2=orth=0.
        assert len(ref)==len(k)
        for l in range(0,len(k),32):
            I=np.arange(l,min(l+32,len(k)));v=lu.solve(np.asfortranarray(B[I].T.toarray()))[s].T
            raw=Y[1][:,I].T[:,:,None]*v[:,None,:];pr=projected(raw)
            p=norm(pr,axis=(1,2));a=norm(raw,axis=(1,2))
            err=max(err,abs(a*1e6-good[I]).max())
            assert (p<=a*(1.+1e-12)).all()
            orth=max(orth,abs(np.sum(pr*q,axis=2)).max())
            for level in LEVELS:
                delta=np.array([level/(1-level*float(ref[i]['rho'])) for i in I])[:,None,None]
                z=delta*raw
                alpha=np.array([.001,-.001])[None,:,None]
                drift=z+alpha*(z+U)
                err2=max(err2,abs(projected(drift)-(1.+alpha)*delta*pr).max())
            for j,i in enumerate(I):
                assert int(ref[i]['member'])==int(x['member_ids'][i])
                allrows.append(dict(**context(g),member=i+1,rho=ref[i]['rho'],full_um=a[j]*1e6,
                    projected_um=p[j]*1e6,remaining=p[j]/a[j] if a[j]>0 else None))
        qa.append(dict(**context(g),before_um=err,id_m=err2,dot_m=orth))
        assert err<1.e-6 and err2<1.e-12 and orth<1.e-12
    assert len(allrows)==54790
    table(out/'members.csv',allrows);table(out/'checks.csv',qa)
    summary=[]
    for (family,),r in list(group(allrows,'family').items())+[(('all',),allrows)]:
        a=col(r,'full_um');b=col(r,'projected_um')
        for d in LEVELS:
            scale=d/(1.-d*col(r,'rho'))/(NOISE*1e6)
            v=a*scale;z=b*scale
            for frames in [1,4,16]:
                signal=v*np.sqrt(frames);p=z*np.sqrt(frames)
                item=dict(family=family,d=d,frames=frames,n=len(r),smaller1=int(sum(signal<1)),
                         after1=int(sum(p<1)),cross=int(sum((signal>=1)&(p<1))),smaller3=int(sum(signal<3)),after3=int(sum(p<3)),
                         median_before=np.median(signal),median_after=np.median(p),q10_keep=np.quantile(b[a>0]/a[a>0],.1),
                         median_keep=np.median(b[a>0]/a[a>0]),loss_half=int(sum(b<.5*a)))
                summary.append(item)
            if family=='all':
                prior=next(h for h in read(RES/'signals/counts.csv') if h['family']=='all' and h['rate']=='35' and h['axis']=='XYZ' and float(h['d'])==d)
                assert int(prior['below1_norm'])==int(sum(v<1))
    table(out/'counts.csv',summary)
    provenance(out/'environment.json',[__file__,RES/'signals/members.csv'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

