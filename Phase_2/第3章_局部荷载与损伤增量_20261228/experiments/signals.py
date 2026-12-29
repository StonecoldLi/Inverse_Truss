"""Ideal response, no identification. Every member of 40 previously published models."""
from bridge import *
def signals(x,g):
    Y,sy=exact(x,return_lu=True)
    B,C,k,K,lu=sy
    rec=[];signs=[];loss=[]
    ranks={(n,a):stations(x,g,n,a) for n in (10,35) for a in ('Z','XYZ')}
    n=len(k);count=int(0)
    S=ranks[35,'XYZ'];O=Y[0][:,S]
    # Adjoint check: selected rows of K^{-1} B' via K^{-1} E.
    obs=S[::max(1,len(S)//12)][:12]
    ee=np.zeros((len(x['free']),len(obs)))
    ee[obs,np.arange(len(obs))]=1.
    adj=(B@lu.solve(ee)).T
    worst=0.;tr=0.
    for i in range(0,n,32):
        ids=np.arange(i,min(i+32,n))
        b=B[ids];v=lu.solve(np.asfortranarray(b.T.toarray()))
        rho=k[ids]*(b@v).diagonal()
        assert min(rho)>-1e-10 and max(rho)<1+1.e-9
        tr+=sum(rho)
        worst=max(worst,abs(v[obs]-adj[:,ids]).max())
        P=Y[1][:,ids].T
        # For any d, signal = scale * d/(1-rho*d). Units um.
        item=dict(rho=rho,N1_N=P[:,0],N2_N=P[:,1])
        for (rate,axis),r in ranks.items():
            xnorm=norm(v[r],axis=0);xmax=abs(v[r]).max(0)
            q=f'p{rate}_{axis}'
            item[q+'_2']=xnorm*norm(P,axis=1)*1e6
            item[q+'_max']=xmax*abs(P).max(1)*1e6
            if rate==35 and axis=='XYZ':
                item[q+'_first']=xnorm*abs(P[:,0])*1.e6
                item[q+'_second']=xnorm*abs(P[:,1])*1.e6
        # d=0.1% and 10%: prescribed proportional force drift of 0.1% in current state.
        for d in (.001,.10):
            alpha=d/(1.-d*rho)
            u=P[:,:,None]*v[S].T[:,None,:]*alpha[:,None,None]
            mag=norm(u,axis=(1,2))
            drift=.001*(u+O)
            size=norm(drift,axis=(1,2))
            item[f'drift{d}_um']=size*1.e6
            item[f'larger{d}']=(size>mag).astype(int)
        for j,t in enumerate(ids):
            rec.append(dict(**context(g),member=t+1,role=x['member_role'][t],**{name:w[j] for name,w in item.items()}))
    assert abs(tr-K.shape[0])<1.e-6
    return rec,dict(**context(g),max_adj_diff_m_N=worst,trace=tr,n=K.shape[0],
          low=sum(1-col(rec,'rho')<.1),s10=len(ranks[10,'Z']),s35=len(ranks[35,'Z']),components=len(S),fd1=norm(O[0]),fd2=norm(O[1]))
def focus(out):
    x=bridge('G49');I=np.array([1742,1741]);g=np.array([1.,0])
    ic=Influence(x,x['F'],I,weight=WEIGHT)
    S=stations(x,'G49')
    h=3*(127-1)+2;ix=np.flatnonzero(x['free']==h).item()
    rows=[]
    for p in (1743,1742):
        for d in [1.e-8,1.e-6]+LEVELS:
            for method,name in [(None,'M'),(g,'G')]:
                dU=ic.delta([p-1],[d],method)[0]
                T=ic.delta([p-1],[d],method,'tangent')[0]
                u=ic.Y[0][0,ix];a=dU[0,ix]
                rows.append(dict(g='G49',member=p,node=127,dir='Z',in_template=int(ix in S),d=d,mode=name,base_mm=u*1e3,
                     delta_um=a*1.e6,tangent_um=T[0,ix]*1.e6,eta=abs(a)/NOISE,drift_um=(u+a)*.001*1.e6,
                     template_max_um=abs(dU[:,S]).max()*1e6,template_D=norm(dU[:,S])/NOISE))
    table(out/'focus.csv',rows)
def run(out):
    assert_fresh(out);start=clock();w=[];rec=[]
    for g in BR:
        x=bridge(g)
        rs,d=signals(x,g);w.extend(rs);rec.append(d)
        print(g,len(w),round(clock()-start,2),flush=True)
    assert len(w)==54790
    table(out/'members.csv',w);table(out/'models.csv',rec)
    outstat=[]
    for (family,),r in list(group(w,'family').items())+[(('all',),w)]:
        rho=col(r,'rho')
        for rate in [10,35]:
            for axis in ['Z','XYZ']:
                head=f'p{rate}_{axis}'
                for d in LEVELS:
                    a=d/(1.-d*rho)/(NOISE*1e6)
                    m=a*col(r,head+'_max');z=a*col(r,head+'_2')
                    h=dict(family=family,rate=rate,axis=axis,d=d,n=len(r),below1_max=int(sum(m<1)),below1_norm=int(sum(z<1)),
                         below3_max=int(sum(m<3)),below3_norm=int(sum(z<3)),p10_max=np.quantile(m,.1),p50_max=np.median(m),
                         p10_norm=np.quantile(z,.1),p50_norm=np.median(z),p90_norm=np.quantile(z,.9))
                    if rate==35 and axis=='XYZ':
                        h.update(below1_first=int(sum(a*col(r,head+'_first')<1)),below1_second=int(sum(a*col(r,head+'_second')<1)))
                        if d in (.001,.10):h['drift_larger']=int(sum(col(r,f'larger{d}')))
                    outstat.append(h)
    table(out/'counts.csv',outstat)
    focus(out);provenance(out/'environment.json',[__file__,BRIDGE/'index.csv',ENGINE/'reanalysis.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);run(cli.parse_args().out)

