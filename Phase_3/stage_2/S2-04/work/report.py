"""Scorer-only aggregations. No reassignment of observations or recalibration."""
def aggregate(stage,name,graphs=G):
    result=[]
    for i in graphs:result.extend(rows(get(stage,i,name+'.csv')))
    return result
def export(name,v):
    table(W/(name+'.csv'),v)
def grouped(records,fields):
    a=defaultdict(list)
    for r in records:a[tuple(r[k] for k in fields.split())].append(r)
    for z in a:yield dict(zip(fields.split(),z)),a[z]
def val(v,k):return [float(r[k]) for r in v if r[k]!='']
def avg(v,k):
    a=val(v,k)
    return float(np.mean(a)) if a else ''
def total(v,k):
    a=val(v,k)
    return int(sum(a)) if a else ''
def pct(v,k,q):
    a=val(v,k)
    return float(np.percentile(a,q)) if a else ''
def summary(meta,v):
    d=dict(**meta,n=len(v),graphs=len(set(r['g'] for r in v)))
    for k in ('in_pool omitted rerank_miss gate_miss post_miss pre_hit gate refused false_list extras top3 unique '
              'either published missing wrong_first coverage interval_empty diverged failed clips accepted '
              'rejected flat boundary converged backtracked same_precision').split():d[k]=total(v,k)
    d.update(clip_cases=sum(int(r['clips'])>0 for r in v),tied_cases=sum(int(r['tie_n'])>1 for r in v),
             no_pool=sum(int(r['pool_n'])==0 for r in v),overflow10=sum(int(r['overflow'])>0 for r in v),
             published_rate=avg(v,'published'),conditional_n=len(val(v,'abs_d_err')),
             MAE=avg(v,'abs_d_err'),coverage_rate=avg(v,'coverage'),L1=avg(v,'L1'),L1_zero=avg(v,'L1_zero'),
             h_n=len(val(v,'H4')),H4=avg(v,'H4'),H4_healthy=avg(v,'H4_healthy'),H4p=avg(v,'H4p'),H4p_healthy=avg(v,'H4p_healthy'),
             avg_residual=avg(v,'best_r'),avg_gap=avg(v,'gap'),fe_mean=avg(v,'fe'),jac_mean=avg(v,'jac'),
             batches_mean=avg(v,'proxy_batches'),median_ms=pct(v,'online_ms',50),p95_ms=pct(v,'online_ms',95),
             screen_median_ms=pct(v,'screen_ms',50),screen_p95_ms=pct(v,'screen_ms',95))
    return d
def paired(rec):
    boot=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026122704]))).integers(0,30,(10000,30))
    weights=np.array([np.bincount(a,minlength=30) for a in boot],float)
    out=[];graph=[]
    for s,v in grouped(rec,'scope'):
        methods={m['method']:w for m,w in grouped(v,'method')}
        for m,w in methods.items():
            for ref in ('zero','physics1','physics5','closed','healthy'):
                if ref==m:continue
                b=methods[ref] if ref!='healthy' else w
                assert all((r['g'],r['j'])==(q['g'],q['j']) for r,q in zip(w,b))
                for k in ('L1','H4','top3','unique','published','pre_hit','best_r'):
                    rk=k if ref!='healthy' else dict(L1='L1_zero',H4='H4_healthy').get(k)
                    if rk is None or any(r[k]=='' or q[rk]=='' for r,q in zip(w,b)):continue
                    new=np.array(val(w,k));old=np.array(val(b,rk))
                    diff=new-old
                    eps=(np.maximum(1e-8,1e-9*np.maximum(new,old)) if k=='H4' else
                         1e-9 if k=='L1' else 1e-6 if k=='best_r' else 0.)
                    sign=-1 if k in ('L1','H4','best_r') else 1
                    plus=diff*sign>eps;minus=diff*sign< -eps
                    if k=='published':sign=1
                    assert sorted(set(int(r['g']) for r in w))==G
                    assert [int(r['g']) for r in w]==np.repeat(G,len(w)//30).tolist()
                    groups=diff.reshape(30,-1)
                    means=groups.mean(1)
                    lo,hi=np.percentile((weights@means)/30,[2.5,97.5])
                    data=dict(**s,method=m,reference=ref,metric=k)
                    out.append(dict(**data,n=len(w),gain=int(plus.sum()),loss=int(minus.sum()),net=int(plus.sum()-minus.sum()),
                            same=int((~(plus|minus)).sum()),delta=float(diff.mean()),lo=lo,hi=hi))
                    for i,x,y,z in zip(G,means,plus.reshape(30,-1),minus.reshape(30,-1)):
                        graph.append(dict(**data,g=i,n=len(y),gain=int(y.sum()),loss=int(z.sum()),net=int(y.sum()-z.sum()),delta=x))
    export('paired',out);export('paired_graph',graph)

def main():
    assert g==0
    grad=aggregate('known','gradients')
    assert len(grad)==1080 and all(r['passed']=='1' for r in grad)
    export('gradients',grad)
    directions=[]
    for f,v in grouped([r for r in grad if float(r['h'])==5e-5],'branch d'):
        a=[r for r in grad if all(r[k]==v[0][k] for k in f)]
        directions.append(dict(**f,n=len(v),nonflat=len(val(v,'cos')),cos_median=pct(v,'cos',50),
          angle_median=pct(v,'angle_deg',50),opposed=sum(t<0 for t in val(v,'cos')),
          J_median=pct(v,'white_J',50),J_physics_median=pct(v,'physics_white_J',50),
          worst_abs_fd=max(val(a,'fd_error_mm')),worst_scaled=max(float(r['fd_error_mm'])/float(r['limit_mm']) for r in a),
          direct_max=max(val(a,'direct_fd_error_mm') or ['']),worst_original=max(val(a,'original_gap_mm'))))
    export('directions',directions)
    export('gate',aggregate('known','gate'))
    export('H4',aggregate('score','H4'))
    export('pools',aggregate('known','pools')+aggregate('submit','pools'))
    tr=io.BytesIO();ntrace=0
    for stage in ('known','submit'):
        for i in G:
            raw=get(stage,i,'traces.csv').read_bytes()
            if not tr.tell():tr.write(raw.split(b'\n',1)[0]+b'\n')
            tr.write(raw.split(b'\n',1)[1]);ntrace+=raw.count(b'\n')-1
    file(W/'traces.csv',tr.getbuffer())
    rec=aggregate('score','recovery')
    assert len(rec)==17160
    export('recovery',rec)
    export('summary',[summary(f,v) for f,v in grouped(rec,'scope method')])
    strata=[]
    for k in ('g','family','scale','design','d','role','weak'):
        vs=[r for r in rec if r[k]!='' and (k not in ('d','role','weak') or r['scope']!='pair')]
        for f,v in grouped(vs,'scope method '+k):
            value=f.pop(k)
            strata.append(summary(dict(**f,axis=k,value=value),v))
    for f,v in grouped([r for r in rec if r['scope'] in ('primary','strong','known')],'scope method d role family'):
        value='|'.join(f.pop(k) for k in ('d','role','family'))
        strata.append(summary(dict(**f,axis='d|role|family',value=value),v))
    export('strata',strata)
    workloads=[]
    for f,v in grouped(aggregate('score','cost'),'scope branch'):
        met=[r for r in v if r['attained']=='1']
        workloads.append(dict(**f,n=len(v),attained=len(met),missed=len(v)-len(met),
                 median_ms=pct(met,'ms',50),p95_ms=pct(met,'ms',95),fe_mean=avg(met,'fe'),
                 jac_mean=avg(met,'jac'),batches_mean=avg(met,'batches'),including_miss_median_ms=pct(v,'ms',50),
                 including_miss_p95_ms=pct(v,'ms',95),
                 **{'n_step'+str(s):sum(r['first_checkpoint']==(f['branch']+str(s) if s else 'zero') for r in met) for s in (0,1,3,5)}))
    export('precision_cost',workloads)
    changes=aggregate('score','changes')
    table(W/'events.csv',aggregate('score','events'),'group g j row scope method reason failed diverged no_pool unscored'.split())
    export('counterexamples',[r for r in changes if r['response']=='better' and r['parameter']=='worse'])
    crosses=[]
    for f,v in grouped(changes,'scope method reference location list_hit parameter response'):
        crosses.append(dict(**f,n=len(v)))
    assert sum(r['n'] for r in crosses)==len(changes)
    export('cross',crosses)
    flags=[]
    for f,v in grouped(changes,'scope method reference'):
        a=[r for r in v if r['response']=='better']
        flags.append(dict(**f,n=len(v),better=len(a),same=sum(r['response']=='same' for r in v),
          worse=sum(r['response']=='worse' for r in v),untested=sum(r['response']=='untested' for r in v),
          both_better=sum(r['parameter']=='better' for r in a),parameter_worse=sum(r['parameter']=='worse' for r in a),
          wrong_first_better=sum(r['location']=='wrong' for r in a),
          right_first_better=sum(r['location']=='correct' for r in a),
          delta_L1=avg(v,'delta_L1'),delta_H4=avg(v,'delta_H4')))
    export('response',flags)
    paired(rec)
    profile=[]
    for stage in ('known','submit'):
        for i in G:
            w=obj(get(stage,i,'worker.json'))
            assert w['repeat_identical'] and w['reads_during_inference']==0
            assert all(b['num_threads']==1 for b in w['before']+w['after'])
            profile.append(dict(stage=stage,**obj(get(stage,i,'checks.json')),peak_worker_mib=w['peak_mib'],
                      setup_ms=w['setup_ms'],same_probe=int(w['repeat_identical']),reads=w['reads_during_inference']))
    assert ntrace==sum(r['traces'] for r in profile)
    export('profile',profile)
