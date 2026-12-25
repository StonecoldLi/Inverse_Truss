"""Join truth only after prediction freeze. Rebuild every submitted observation in a different order."""
def main():
    receipt0=obj(bound('resolve','submission.json'))
    pred=bound('resolve','submitted.csv')
    gate=obj(bound('freeze','commit.json'))
    assert inputs[key(pred)]==receipt0['submitted_sha'] and receipt0['commit_sha']==inputs[key(W/'commit.json')]
    assert gate['at']<receipt0['at']<now()
    verified=now()
    evaluator=module('old_evaluator',base('score.py'))
    lookup={(int(r['g']),int(r['j'])):r for r in rows(base('labels.csv'))}
    assert len(lookup)==1200
    repeat={(int(v['g']),int(v['j']),int(v['rep'])):v for v in rows(bound('freeze','repeats.csv'))}
    submissions={(int(v['g']),v['cfg'],int(v['j'])):v for v in rows(pred)}
    results=[]; events=[]; checks=[]; layout=[]; costs=[]; timing=defaultdict(list)
    for v in rows(bound('freeze','online.csv')):timing[int(v['g']),v['ref']].append(float(v['ms']))
    orig={(int(v['g']),v['cfg']):v for v in rows(base('cost.csv'))}
    cuts={(int(r['g']),r['cfg']):r for r in rows(bound('freeze','cuts.csv'))}
    eventkeys='g j case cfg scope d alarm failed refusal over_budget unique_hit empty_ci failure'.split()
    for i in G:
        budget()
        x=arrays(base(f'artifacts/generate/g{i}/identity.npz'))
        frames=arrays(base(f'artifacts/generate/g{i}/frames.npz'))
        source='pilot' if i in (35,44,53) else 'design'
        operator=arrays(base(f'artifacts/{source}/g{i}/operator.npz'))
        free=x['free']; sd=operator['sigma']; nz=int((free%3==2).sum())
        assert len(free)==len(sd)
        znodes=set(free[free%3==2]//3)
        e=np.empty((3,40,len(free),2)); e[0]=frames['eta']
        for j in range(40):
            r=lookup[i,j]
            oldpair=np.random.Generator(np.random.PCG64([2026122502,i,int(r['row'])])).standard_normal((2,len(free),2))
            assert r['noise_sha']==digest(oldpair) and np.array_equal(e[0,j],oldpair[1]-oldpair[0])
            for rep in (2,3):
                pair=np.random.Generator(np.random.PCG64([2026122603,i,j,rep])).standard_normal((2,len(free),2))
                record=repeat[i,j,rep]
                e[rep-1,j]=pair[1]-pair[0]
                assert record['frame_sha']==digest(pair) and record['eta_sha']==digest(e[rep-1,j])
        data=frozen_layout(i)
        s0={r['cfg']:r for r in extract(data)}
        for name,r in s0.items():
            a,n,k,m=[r[t] for t in ('arm','noise','rate','rep')]
            c=cuts[i,name]
            idx=r['slots']
            dofs=free[idx]; nodes=dofs//3
            p=(k*nz+99)//100
            assert p==len(idx)==len(set(idx)) and int(c['q'])==2*m*p
            if a=='z_rep3':assert np.array_equal(r['order'],operator[f'{k}_site']) and m==3
            if a=='axis_reopt':assert set(nodes)==set(free[operator['10_site']]//3)
            if a=='axis_reseat':assert set(nodes)==set(free[s0[n+'10_z_reopt']['slots']]//3)
            if a.endswith('_tri'):assert set(nodes)<=znodes
            mask=np.array([v not in znodes for v in nodes])
            if a=='one_tri':assert len(set(nodes))==p
            xn,yn,zcount=np.bincount(dofs%3,minlength=3)
            rank={v:k0 for k0,v in enumerate(r['order'],1)}
            spec=sd[idx]
            if n=='mid':spec=np.sqrt(spec*.01)
            if n=='fixed':spec=np.full_like(spec,.01)
            if n=='equal':spec=np.broadcast_to(sd[free%3==2][0],spec.shape)
            assert np.array_equal(spec,r['sigma'])
            for h,(dof,slot) in enumerate(zip(dofs,idx)):
                for rep in range(1,m+1):
                    layout.append(dict(g=i,cfg=name,ref=c['ref'],selection_rank=rank[slot],input_rank=h*m+rep,repeat=rep,
                        slot0=slot,dof0=dof,node_index0=dof//3,node_id=x['node_ids'][dof//3],axis='XYZ'[dof%3],
                        sign='+1',unit='mm',z_constrained=int(mask[h]),sigma_C06_mm=spec[h,0],sigma_WX_mm=spec[h,1]))
            for j in range(40):
                # Assemble each repetition independently. Bind channel order before joining to a label.
                raw=[frames['signal'][j,idx]+e[l,j,idx]*spec for l in range(m)]
                u=np.stack(raw,axis=1)
                v=submissions[i,name,j]
                assert digest(u)==v['input_sha'] and v['cut']==c['cut'] and v['ref']==c['ref']
                row=evaluator.score(v,lookup[i,j],split[i])
                results.append(row)
                if any(row[f] for f in ('refusal','failed','over_budget','failure','empty_ci')):
                    events.append({t:row[t] for t in eventkeys})
            ref=c['ref']
            if c['source']=='1.0.0':
                old=orig[i,ref]
                median,p95=old['median_ms'],old['p95_ms']
            else:
                values=timing[i,ref]
                assert len(values)==40
                median,p95=np.percentile(values,[50,95])
            costs.append(dict(g=i,cfg=name,noise=n,rate=k,arm=a,ref=ref,alias=c['alias'],source=c['source'],
                 family=split[i]['family'],scale=split[i]['scale'],nZ=nz,target_p=p,stations=len(set(nodes)),
                 components=p,X=xn,Y=yn,Z=zcount,extra_axes=p-len(set(nodes)),
                 support_horizontal_channels=int(mask.sum()),support_horizontal_stations=len(set(nodes[mask])),
                 repeats=m,loads=2,healthy_frames=2*m,current_frames=2*m,frames=4*m,scalars=4*m*p,delta_q=2*m*p,
                 install_hours='NA',currency_cost='NA',gain_at_noise=r['gain'],
                 timed=40,median_ms=median,p95_ms=p95))
        checks.append(dict(g=i,signals=40,verified_input_hashes=840,first_shared=40,repeats_checked=80,
                    e0_ms=float(np.mean(e[0]**2)),e1_ms=float(np.mean(e[1]**2)),e2_ms=float(np.mean(e[2]**2)),
                    cross01=float(np.mean(e[0]*e[1])),cross02=float(np.mean(e[0]*e[2])),cross12=float(np.mean(e[1]*e[2])),
                    avg_ms=float(np.mean(e.mean(axis=0)**2)),design_s=float(data['elapsed_s'])))
        del operator
    assert len(results)==len(submissions)==25200 and len(costs)==630
    table(W/'scored.csv',results)
    table(W/'layout.csv',layout)
    table(W/'cost.csv',costs)
    table(W/'pairing_checks.csv',checks)
    table(W/'exceptions.csv',events,eventkeys)
    table(W/'failures.csv',[v for v in events if v['failure'] or v['failed'] or v['refusal'] or v['over_budget']],eventkeys)
    dump(W/'score_status.json',dict(version=V,verified_at=verified,submitted_at=receipt0['at'],counts=len(results),
         events=len(events),totals={k:sum(int(v[k]) for v in results) for k in ('failed','refusal','over_budget','empty_ci','missing')}))
