"""All upper nodes, specified single-member reduction. No observations or identification."""
from bridge import *
from bounded import prepare
from stations import top,mkrows,columns,pick,dipoles,value,uniform_cap

def true_block(Y,sy,I,Pobs,Zobs):
    a=dipoles(sy[0],sy[2],I)
    V=sy[-1].solve(np.asfortranarray(a.T.toarray()))
    r=(a@V).diagonal()
    assert min(r)>=-1.e-10 and max(r)<=1.+1.e-9
    return V[Pobs].T,V[Zobs].T,r

def direct_check(x,g,node,obs,sy,post,p,z,r,m):
    f=x['free'];i=abs(p).argmax(1)
    F=np.zeros((2,x['xyz_m'].size));F[0,f[post[i[0]]]]=-1000.
    F[1,f[post]]=-1000./len(post)
    ans=exact(x,F)
    d=refactor_change(x,F,*sy[:3],ans,[m],[.1])[0][0][:,obs]
    pred=np.vstack([value(p,z,r,s,.1) for s in (i,None)])
    err=abs(d-pred).max(axis=1)
    assert err.max()<1.e-12
    return dict(**context(g),member=int(x['member_ids'][m]),node=int(x['node_ids'][node[i[0]]]),
           positions=len(post),stations=len(obs),point_max_err_m=err[0],uniform_max_err_m=err[1],
           best_um=norm(d[0])*1.e6,uniform_um=norm(d[1])*1.e6)

def run(out,models,trial):
    assert_fresh(out);start=clock();stat=[];vstat=[];direct=[]
    cfg=jread(RES/'bounded/bounded.json')
    parent=out/'models';parent.mkdir(exist_ok=True)
    for g in models:
        x=bridge(g);obs=stations(x,g);pos,node=top(x)
        op,h=prepare(x,cfg['cut'],verify=True);rows=mkrows(op)
        Y,sy=exact(x,return_lu=True)
        n=len(op.k);best=members(x,g)[0][0]
        ids=x['member_ids'];nid=x['node_ids'][node]
        nsel=np.arange(min(n,48)) if trial else np.arange(n)
        if best not in nsel:nsel=np.r_[nsel,best]
        chk=defaultdict(list);allrows=[];rawrows=[];ment=[]
        for beg in range(0,len(nsel),32):
            I=nsel[beg:beg+32]; J=np.arange(len(I))
            p,z,r=true_block(Y,sy,I,pos,obs)
            if best in I:
                w=I==best
                direct.append(direct_check(x,g,node,obs,sy,pos,p[w],z[w],r[w],best))
            # For fixed d, the ratio is independent of the station and of d whenever the true signal is nonzero.
            a=abs(p);t=a.argmax(1);mx=a[J,t];uni=abs(p.mean(axis=1));med=np.median(a,axis=1)
            sn=norm(z,axis=1);peak=abs(z).max(axis=1)
            scale=sn*1.e9
            for j,m in enumerate(I):
                rawrows.append(dict(g=g,member=int(ids[m]),role=x['member_role'][m],positions=len(pos),best_node=int(nid[t[j]]),
                    rho=r[j],best0_um=(scale*mx)[j],median0_um=(scale*med)[j],uniform0_um=(scale*uni)[j],
                    best_single0_um=(peak*mx*1e9)[j]))
            for step,P,Z,R,b in columns(op,cfg,rows,I,pos,obs):
                ix,unique,cert=pick(P,b[0])
                actual=a[J,ix]
                ratio=np.divide(actual,mx,out=np.zeros(len(t)),where=(mx>0)&(sn>0))
                pr=abs(R-r);pz=abs(Z-z).max(axis=1);pp=abs(P-p).max(axis=1)
                cp=abs(P).max(axis=1);cz=abs(Z).max(axis=1)
                ok=(sn>0)&(mx>0)
                flag=(ratio>=.99)&ok
                base=dict(arm=step,ok=ok,unique=unique,near=flag,close=cert,wrong=cert&(~flag)&ok,same=t==ix,
                          wrongstrict=unique&(t!=ix),clip=(R<0)|(R>1),capP=b[0],capZ=b[1],capR=b[2],
                          errP=pp,errZ=pz,errR=pr,missP=pp>b[0],missZ=pz>b[1],missR=pr>b[2])
                for d in LEVELS:
                    coeff=d/(1.-d*r)
                    maximum=coeff*scale*mx
                    real=coeff*scale*actual
                    P0=value(p,z,r,ix,d);P1=value(P,Z,R,ix,d)
                    errsel=abs(P0-P1).max(axis=1)*1e6
                    # Algebraic upper check for all output x load pairs using actual column errors.
                    # Uses max |a-a'|*max |b| + max |a'|*max |b-b'|, and true coefficient difference.
                    ap=d/(1.-d*np.clip(R,0.,1.))
                    check=1.e9*(coeff*(pz*mx+cz*pp)+coeff*ap*abs(r-np.clip(R,0.,1.))*cz*cp)
                    bound=uniform_cap(P,Z,b,d)*1e6
                    rec=dict(**base,err_sel_um=errsel,check_all_um=check,holdout=check>bound,
                        badsel=errsel>bound,bound_um=bound,ratio=ratio,lost_um=maximum-real,gain_um=maximum-coeff*scale*uni,
                        raw_um=maximum,uniform_um=coeff*scale*uni,median_um=coeff*scale*med,selected_um=real)
                    chk[step,d].append(rec)
                    if d==.1:
                        for j,m in enumerate(I):
                            allrows.append(dict(g=g,step=step,member=int(ids[m]),choice=int(nid[ix[j]]),same=int(ix[j]==t[j]),
                                ratio=ratio[j],strict=int(unique[j]),over99=int(cert[j]),Pmax=cp[j],Zmax=cz[j],rho=R[j],
                                errP=pp[j],errZ=pz[j],errR=pr[j],bP=b[0][j],bZ=b[1][j],bR=b[2][j],
                                error10_um=errsel[j],check10_um=check[j],bound10_um=bound[j]))
        assert len(allrows)==3*len(nsel)
        table(parent/(g+'_pred.csv'),allrows);table(parent/(g+'_ref.csv'),rawrows)
        for (s,d),li in chk.items():
            w={k:np.concatenate([v[k] for v in li]) for k in li[0] if k!='arm'}
            item=dict(**context(g),step=s,drop=d,m=len(nsel),loads=len(pos),checks=len(nsel)*len(pos)*len(obs),min_chol=h['lifted_min_chol'])
            for name,u in w.items():
                if u.dtype.kind=='b':item[name]=int(u.sum())
                else:
                    item[name+'_max']=float(u.max())
                    item[name+'_med']=float(np.median(u))
            for a in ['raw','uniform','median','selected']:
                item[a+'_weak']=int(sum(w[a+'_um']<NOISE*1e6))
            item['num01']=int(sum(w['bound_um']<=.01))
            item['num6']=int(sum(w['bound_um']<=1.e-6))
            item['fail6']=int(sum((w['bound_um']<=1.e-6)&(w['check_all_um']>1.e-6)))
            item['fail01']=int(sum((w['bound_um']<=.01)&(w['check_all_um']>.01)))
            stat.append(item)
        vstat.append(dict(**context(g),n=len(nsel),nodes=len(pos),channels=len(obs),rows=len(allrows),
                   maxp=max(i['errP'] for i in allrows),prank=op.dim))
        print(g,len(nsel),len(pos),len(obs),round(clock()-start,1),flush=True)
    table(out/'assess.csv',stat);table(out/'structures.csv',vstat);table(out/'direct.csv',direct)
    provenance(out/'environment.json',[__file__,ENGINE/'stations.py',ENGINE/'bounded.py',RES/'bounded/bounded.json'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--models',nargs='+')
    cli.add_argument('--smoke',action='store_true')
    p=cli.parse_args()
    run(p.out,p.models or list(BR),p.smoke)

