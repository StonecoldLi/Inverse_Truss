"""Bind channel order, costs, cut references and anonymous submissions, without labels."""
def main():
    layout=io.StringIO(newline='')
    lw=csv.writer(layout,lineterminator='\n')
    lw.writerow('g cfg rate noise arm ref input_rank selection_rank slot0 dof0 node_index0 node_id x_m y_m z_m axis sign unit sigma_C06_mm sigma_WX_mm'.split())
    graphs=[]; costs=[]; cuts=[]; checks=[]; preds=[]; missing=[]; probes=[]; online=[]; prep=[]
    names=[cfg(r,a,n) for r,a,n in configlist()]
    assert len(names)==len(set(names))==58
    for i in G:
        budget()
        x=arrays(get('generate',i,'identity.npz'))
        f=x['free']
        G0,N,mu,sd,lays,stats=get_design(i)
        specs=bundle(i,x,G0,N,mu,sd,lays)
        assert set(names)-{s['cfg'] for s in specs}=={'main100_z3'} and len(specs)==57
        graph={**split[i],**stats}
        assert int(graph['free_z'])==int(graph['axis_free_z'])==int(graph['tri_nodes'])
        for a,axis in enumerate('XYZ'):
            for l,load in enumerate(('C06','WX')):
                sel=f%3==a
                rms=np.sqrt(np.mean(mu[sel,l]**2))
                assert np.allclose(sd[sel,l],max(.01,.005*rms),atol=1e-13,rtol=0)
                graph[axis+'_'+load+'_rms_mm']=rms
                graph[axis+'_'+load+'_sigma_mm']=sd[sel,l][0]
        graphs.append(graph)
        scores={}
        for stage in ('main','extend'):
            for v in rows(get(stage,i,'scores.csv')):
                k=(v['ref'],int(v['stream']))
                assert k not in scores and int(v['g'])==i
                assert inputs[key(get(stage,i,Path(v['path']).name))]==v['sha256']
                scores[k]=v
        vpreds=rows(get('submit',i,'submitted.csv'))
        t=defaultdict(list)
        for r in rows(get('submit',i,'online.csv')):
            t[r['ref']].append(float(r['ms']))
            online.append(r)
        load={v['cfg']:v for v in rows(get('submit',i,'prep.csv'))}
        prep.extend(load.values())
        probe=rows(get('submit',i,'probes.csv'))
        assert all(v['equal']==v['blocked']=='1' and int(v['order_tests'])==4 for v in probe)
        probes.extend(probe)
        assert obj(get('submit',i,'worker.json'))['real_open']
        assert len(scores)==2*len(load)==2*len(t)==2*len(probe)==2*stats['models']
        assert len(vpreds)==len(specs)*40
        sz=int(graph['free_z'])
        for j,s in enumerate(specs):
            rate,arm,noise,name,ref=[s[k] for k in ('rate','arm','noise','cfg','ref')]
            rec=dict(g=i,cfg=name,rate=rate,noise=noise,arm=arm,ref=ref,alias=int(ref!=name),signature=s['signature'])
            cal,val=scores[ref,1],scores[ref,2]
            assert cal['seed']!=val['seed'] and cal['cut']==val['cut'] and cal['model_id']==val['model_id']
            cuts.append({**rec,**cal})
            checks.append({**rec,**val})
            p=(rate*sz+99)//100
            slots,order,sg=s['slots'],s['order'],s['sigma']
            rank={int(k):b for b,k in enumerate(order,1)}
            m=len(slots)
            assert m==len(rank)==p*(3 if arm in ('xyz','z3') else 1)
            assert np.array_equal(np.sort(slots),np.sort(order)) and len(set(slots))==m
            assert int(cal['q'])==2*m and len(t[ref])==40
            d=f[slots]
            axes=np.bincount(d%3,minlength=3)
            h=np.bincount(d//3)
            nj=int(np.count_nonzero(h))
            assert h.max()<=3
            if arm=='xyz':assert nj==p and list(axes)==[p]*3
            if arm in ('geo','z','site','z3'):assert nj==m==axes[2]
            if arm in ('rand','axis','one'):assert nj==m
            if arm in ('rand','axis','xyz'):assert set(d//3)==set(f[lays[rate,'site']]//3)
            if arm=='site':assert np.array_equal(order,lays[rate,'z'])
            if rate==10:assert p==int(split[i]['p'])
            costs.append(dict(**rec,status='ok',reason='',nZ=sz,target_p=p,required_components=m,
                components=m,X=axes[0],Y=axes[1],Z=axes[2],stations=nj,one_axis=int(sum(h==1)),two_axes=int(sum(h==2)),
                three_axes=int(sum(h==3)),extra_axes=m-nj,loads=2,healthy_frames=2,current_frames=2,frames=4,
                healthy_scalars=2*m,current_scalars=2*m,scalars=4*m,extra_scalars_vs_p=4*(m-p),extra_frames=0,
                install_hours='NA',currency_cost='NA',gain_main=stats[f'J{rate}_{arm}'],members=len(N),q=2*m,
                nominal_setup_s=cal['prepare_s'],cal_s=cal['simulate_s'],verify_s=val['simulate_s'],source=cal['source'],
                inference_prep_s=load[ref]['prepare_s'],timed=40,median_ms=np.median(t[ref]),p95_ms=np.percentile(t[ref],95)))
            for b,(slot,dof,st) in enumerate(zip(slots,d,sg),1):
                k=dof//3
                lw.writerow([i,name,rate,noise,arm,ref,b,rank[slot],slot,dof,k,x['node_ids'][k],
                             *x['xyz_m'][k],'XYZ'[dof%3],'+1','mm',*st])
            for k,v in enumerate(vpreds[40*j:40*(j+1)]):
                assert (int(v['g']),int(v['j']),v['cfg'],v['ref'],v['cut'])==(i,k,name,ref,cal['cut'])
        preds.extend(vpreds)
        item=dict(g=i,cfg='main100_z3',rate=100,noise='main',arm='z3',nZ=sz,target_p=sz,required_components=3*sz,
                  reason='3p>nZ; distinct free Z exhausted',status='unavailable')
        missing.append(item)
        costs.append({k:item.get(k,'') for k in costs[0]})
        del G0
    assert len(preds)==68400 and len(cuts)==1710 and len(costs)==1740
    summary=[]
    for name in names:
        a=[v for v in checks if v['cfg']==name]
        if not a:continue
        assert len(a)==30
        k=sum(int(v['alarms']) for v in a)
        n=sum(int(v['n']) for v in a)
        rates=[float(v['rate_fp']) for v in a]
        summary.append(dict(cfg=name,graphs=len(a),aliases=sum(v['alias'] for v in a),alarms=k,n=n,
            rate=k/n,min_graph=min(rates),max_graph=max(rates),se_conditional=math.sqrt(sum(r*(1-r)*10000 for r in rates))/n))
    file(W/'layout.csv',layout.getvalue().encode())
    for name,a in [('graphs',graphs),('cost',costs),('unavailable',missing),('cuts',cuts),('null_check',checks),
                 ('null_summary',summary),('probes',probes),('online',online),('prep',prep),('submitted',preds)]:
        table(W/(name+'.csv'),a)
    dump(W/'submission.json',dict(version=engine.VERSION,at=now(),scope='g25..54',configured=len(costs),available=len(cuts),
          unique_models=len(probes),predictions=len(preds),sha256=dict(writes)))
