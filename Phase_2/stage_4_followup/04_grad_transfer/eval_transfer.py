"""Post-freeze load transfer. Known damaged member and rate. Every reference is checked by reassembly."""
from transfer_model import *
from load_basis import holdout,NAMES
from measures import pressure
from physical import trial,ritz,restore,predict_basis
import argparse
def effects(x,Y,i,d=.10):
    p=x['area_m2'].copy();p[i]*=1-d
    return dict(x,area_m2=p)
def phys(x,physical):
    sd=system(x);T,E,desc=trial(x,sd);F=x['F']
    pred={('V64',0):ritz(x,F,T[:,:54]+T[:,54:108],*sd)}
    for seed,net in physical.items():
        with torch.no_grad():
            alpha,W=net(to_t(desc[None]),to_t(E[None]))
        V=T[:,:54]+alpha.item()*T[:,54:108]+T[:,108:]@W[0].numpy()
        pred['Learned',seed]=ritz(x,F,V,*sd)
    return pred
def flags(name,s,z,i):
    return name+'_'+str(s)+'_'+str(i)+'_'+z
def one(t,rows,out,graph,heads,physical):
    st=time.perf_counter()
    dv=view('dev');ids=dv.ids(t);x=dv.inputs(t,['C06']);F,_,_=holdout(x);x=dict(x,F=F)
    z=x['free']%3==2
    Y,(bf,bc,k,K,lu)=exact(x,return_lu=True)
    FE=[Y[0][:,z],Y[1]]
    P=phys(x,physical)
    features={s:nominal(x,net) for s,net in graph.items()}
    for s,net in graph.items():P['GNN',s]=predict(net,x)
    crit=[pressure(row,row)[0] for row in FE[1]]
    assert all(len(q) for q in crit)
    out.mkdir(parents=True,exist_ok=True)
    results=[];proof=[];records={};maxrel=0.
    mids=ids['member_ids'].astype(int)
    with gzip.open(out/'critical.csv.gz','wt',encoding='utf-8-sig',newline='') as w:
        w.write('tag,band,changed_member,key,arm,seed,critical_member,nominal_N,actual_N,predicted_N,increment_N,deficit_N,inc_only_deficit_N\n')
        for r in rows:
            for side in (1,2):
                mid=int(r[f'id{side}']);i,=np.flatnonzero(mids==mid);d=.1;y=effects(x,Y,i,d)
                h=dict(tag=t,band=r['range'],pair=int(r['pair']),changed_member=mid,hops=int(r['hops'+str(side)]),role=r['role'],drop=d)
                b=bf.getrow(i).toarray().ravel()
                v=lu.solve(b);chi=k[i]*(b@v);coef=d/(1-d*chi)
                H=k*(bf@v);H[i]-=1
                dz=coef*Y[1][:,i,None]*v[z][None]
                dN=coef*Y[1][:,i,None]*H[None]
                du=coef*Y[1][:,i,None]*v[None]
                dr=(bc.T@dN.T).T
                truth=[Y[0]+du,Y[1]+dN,Y[2]+dr];ref=exact(y)
                err=[relative(q,p,f) for q,p,f in zip(truth,ref,FLOOR)]
                assert max(err)<1e-8
                pp=phys(y,physical)
                for s,net in graph.items():pp['GNN',s]=predict(net,y)
                pred={}
                for (a,s),p in P.items():
                    q=pp[a,s]
                    pred[a,s]=(q[0][:,z]-p[0][:,z],q[1]-p[1],p[1])
                for (a,s),net in heads.items():
                    inc=increment(features[s],i,d,net)
                    pred[a,s]=(inc[0],inc[1],P['GNN',s][1])
                pred['Rank1',0]=(dz,dN,Y[1])
                pred['Reassembled',0]=(ref[0][:,z]-FE[0],ref[1]-FE[1],Y[1])
                pred['NoUpdate',0]=(np.zeros_like(dz),np.zeros_like(dN),Y[1])
                for j,key in enumerate(NAMES):
                    I=crit[j];T=truth[1][j,I];pr=np.maximum(-T,0);q=-Y[1][j,I]
                    B=norm(dz[j]);actual=dz[j]
                    both=dict(h,key=key,count=len(I),z_norm_m=B,near_z=int(B<=1e-12),z_count=actual.size,
                        true_Ni_N=Y[1][j,i],max_press_N=pr.max(),min_press_N=pr.min(),zero_press=int((pr==0).sum()))
                    proof.append(dict(both,chi=chi,denominator=1-d*chi,e_u=err[0],e_N=err[1],e_R=err[2],
                        delta_z_m=norm(ref[0][j,z]-FE[0][j]-actual),delta_N_N=norm(ref[1][j]-Y[1][j]-dN[j])))
                    for (arm,s),(Zu,NN,healthy) in pred.items():
                        delta=NN[j,I];Z=Zu[j]-actual;uf=norm(Z)
                        fp=healthy[j,I]+delta;fi=Y[1][j,I]+delta
                        under=np.maximum(0,pr-np.maximum(-fp,0));isol=np.maximum(0,pr-np.maximum(-fi,0))
                        def measures(N,loss,prefix=''):
                            valid=pr>1e-6
                            return {prefix+k:v for k,v in dict(rmse_N=norm(N-T)/np.sqrt(len(T)),B_N=loss.mean(),
                              B_max_N=loss.max(),B_over_max=loss.mean()/pr.max() if pr.max()>1e-6 else '',
                              B_over_rod=np.mean(loss[valid]/pr[valid]) if valid.any() else '',
                              B_nominal_max=loss.mean()/q.max(),B_nominal_rod=np.mean(loss/q)).items()}
                        assert np.isfinite([uf,*fp,*fi]).all()
                        results.append(dict(both,arm=arm,seed=s,z_rel=uf/max(1e-12,B),z_err_m=uf,z_rmse_um=uf*1e6/np.sqrt(Z.size),
                            **measures(fp,under),**measures(fi,isol,'isolate_')))
                        if arm in ('Delta','Adjoint','GNN','Rank1','V64','Learned'):
                            text=''.join(f"{t},{r['range']},{mid},{key},{arm},{s},{mids[I[h0]]},{-q[h0]:.11g},{T[h0]:.11g},{fp[h0]:.11g},{delta[h0]:.11g},{under[h0]:.11g},{isol[h0]:.11g}\n" for h0 in range(len(I)))
                            w.write(text)
                if len(proof)%24==0:print(t,'cases',len(proof),'elapsed',round(time.perf_counter()-st,1),flush=True)
    table(out/'transfer.csv',results);table(out/'rank.csv',proof)
    dump(out/'transfer_done.json',dict(tag=t,seconds=time.perf_counter()-st,n=len(proof),rows=len(results)))
def main():
    assert all(jread(FOLDER/f'{arm}_{s}.json')['step']==20000 for arm in ('Delta','Adjoint') for s in SEEDS)
    proj=read(GRAD/'transfer_projection.csv')
    assert len(proj)==81
    graph={s:getmodel(NET/f'net_{s}.pt') for s in SEEDS}
    heads={(a,s):restore_delta(a,s) for s in SEEDS for a in ['Delta','Adjoint']}
    physical={s:restore(BAS/f'net_{s}.pt') for s in SEEDS}
    pairs=defaultdict(list)
    for r in read(GRAD/'pairs.csv'):pairs[r['tag']].append(r)
    for t,r in pairs.items():
        directory=FOLDER/t
        if not (directory/'transfer_done.json').exists():one(t,r,directory,graph,heads,physical)
        if '--first' in sys.argv:return
    for n in ['transfer','rank']:
        table(GRAD/f'{n}_cases.csv',[r for t in pairs for r in read(FOLDER/t/(n+'.csv'))])
    print('elapsed',sum(jread(FOLDER/t/'transfer_done.json')['seconds'] for t in pairs),flush=True)
if __name__=='__main__':main()
