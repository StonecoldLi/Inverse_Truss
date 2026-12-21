"""03.4 paired, same-source point diagnostics on the exact 01.2 cases."""
from score03 import snapshots
from model03 import *
def run():
    snaps=snapshots(True)
    logs=[];bygraph=[];support=[];pointrows=rows(S/'01/point_keys.csv')
    paired=defaultdict(lambda:defaultdict(list))
    for t in read(S/'02/plan.json')['cross']:
        x=dev.inputs(t,['C01']);ids=dev.ids(t);G=graph(x)
        rs=[r for r in pointrows if r['tag']==t]
        assert len(rs)==24
        f=S/'01'/rs[0]['file'];assert all(r['sha256']==sha(f) for r in rs)
        d=load(f)
        assert np.array_equal(d['member_id'],ids['member_ids']) and np.array_equal(d['free_dof'],x['free'])
        assert [r['load'] for r in rs]==list(d['load'])
        F=np.zeros((24,x['xyz_m'].size));F[:,x['free']]=d['Ffree_N']
        Y=[d[k] for k in ['u_m','N_N','R_N']]
        spdist=distance(x,np.unique(x['fixed']//3))
        top=np.unique(x['connectivity'][x['member_role']=='upper_chord'])
        top=top[np.isin(top*3+2,x['free'])]
        support.append(dict(**meta(t),free_top_z=len(top),far4=(spdist[top]>4).sum(),maximum=spdist[top].max()))
        D=[]
        for j,r in enumerate(rs):
            node=int(r['node0'])
            assert r['node_id']==ids['node_ids'][node]==d['node_id'][j] and r['parent']==str(d['parent'])
            assert np.array_equal(sources(x,F[j]),[node]) and F[j,3*node+2]==-1000 and norm(F[j])==1000
            D.append(reach(x,F[j]))
        L=features(x,F);bybin=defaultdict(list)
        for info,W in snaps:
            if info['arm'] not in ['B01','B11']:continue
            seed=info['seed']
            for enabled in ([True,False] if info['arm']=='B11' else [True]):
                arm=info['arm'] if enabled else 'B11_off'
                P=prediction(x,G,F,W,local=enabled,features0=L)
                if arm=='B11':on=P
                for j,(q,y,p,floor) in enumerate(zip(Q,Y,P,o.FLOOR)):
                    for h,r in enumerate(rs):
                        dist=D[h][j]
                        if arm=='B11_off':
                            assert np.array_equal(p[h,dist>4],on[j][h,dist>4])
                        delta=p[h]-y[h];truth=norm(y[h]);den=max(truth,floor)
                        total=(norm(delta)/den)**2;vals=[]
                        for name,mask in [('0-4',dist<=4),('5-8',(dist>4)&(dist<=8)),('9+',dist>=9)]:
                            n=int(mask.sum());v=norm(delta[mask])**2/den**2
                            local=norm(y[h,mask])
                            rmse=norm(delta[mask])/np.sqrt(n) if n else ''
                            logs.append(dict(**meta(t),seed=seed,arm=arm,step=info['step'],key=r['load'],node=r['node_id'],
                                support_hop=spdist[int(r['node0'])],q=q,bin=name,count=n,valid=int(n>0),
                                truth_norm=truth,near_zero=int(truth<=floor),bin_truth_norm=local if n else '',
                                bin_near_zero=int(local<=floor) if n else '',RMSE=rmse,contribution=v if n else '',total=total))
                            vals.append(v)
                            if n:bybin[seed,arm,q,name].append((rmse,v,total))
                        assert abs(sum(vals)-total)<1e-10*max(1.,total)
                        if (dist<=4).any() and (dist>4).any():
                            paired[seed,q,t,h][arm]=[vals[0],sum(vals[1:]),total]
        for (seed,arm,q,name),lst in bybin.items():
            a=np.mean(lst,axis=0)
            bygraph.append(dict(**meta(t),seed=seed,arm=arm,q=q,bin=name,valid=len(lst),planned=24,RMSE=a[0],contribution=a[1],total=a[2]))
    assert len(logs)==216*3*3*3*3
    table('distance_bins.csv',logs);table('distance_by_parent.csv',bygraph);table('support_distance.csv',support)
    gr=[];summary=[]
    for seed,q in product(seeds,Q):
        pts=defaultdict(list)
        for (s,c,t,h),arms in paired.items():
            if (s,c)!=(seed,q):continue
            assert set(arms)=={'B01','B11','B11_off'}
            pts[t].append([arms[a] for a in ['B01','B11','B11_off']])
        means=[]
        for t,lst in pts.items():
            z=np.mean(lst,0);means.append(z)
            gr.append(dict(**meta(t),seed=seed,q=q,valid=len(lst),**{a+'_'+k:z[i,j] for i,a in enumerate(['B01','B11','B11_off']) for j,k in enumerate(['near','far','total'])}))
        families=len(set(t.split('_')[1] for t in pts))
        if not means:
            summary.append(dict(seed=seed,q=q,graphs=0,families=0,paired=0,condition=0));continue
        base,on,off=np.mean(means,0)
        ok=base[0]>1e-12 and base[1]>1e-12 and on[2]>1e-12
        near=1-on[0]/base[0] if base[0]>1e-12 else None
        frac=on[1]/on[2] if on[2]>1e-12 else None
        passed=len(pts)>=6 and families==3 and ok and near>=.05 and on[1]>=base[1] and frac>=.5
        summary.append(dict(seed=seed,q=q,graphs=len(pts),families=families,paired=sum(map(len,pts.values())),condition=int(passed),
            B01_near=base[0],B11_near=on[0],off_near=off[0],B01_far=base[1],B11_far=on[1],off_far=off[1],
            near_gain=near,far_gain=1-on[1]/base[1] if base[1]>1e-12 else '',far_share=frac))
    table('near_far.csv',gr);table('condition_B.csv',summary)
    print(Counter(r['q'] for r in summary if r['condition']))
if __name__=='__main__':run()

