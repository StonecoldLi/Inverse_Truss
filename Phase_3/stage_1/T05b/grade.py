def main():
    for f in ('submission','meter_commit','request_commit','node_commit'):verify(f+'.json')
    assert readj('third.json')['submission']==sha(R/'submission.json')
    truth=rows('truth.csv');submitted=rows('submitted.csv')
    out=score(truth,submitted,rows('candidates.csv'),[])
    for f,data in out.items():
        if f!='score_failures.csv':table(f,data)
    key=lambda r:(r['layout'],r['method'],r['id'])
    answers={key(r):r for r in submitted}
    known={v['id'] for v in truth if v['known']=='1'}
    acc=defaultdict(list);selection=defaultdict(list)
    for v in out['scored.csv']:
        k=key(v)[:2]
        if v['target']:acc[k].append(v)
        if v['id'] in known:selection[k].append(v)
    def counts(l,m,v):
        return dict(layout=l,method=m,healthy=sum(1-r['target']for r in v),targets=sum(r['target']for r in v),
            **{k:sum(r[k]for r in v)for k in ['false_alarm','screened','alarm','hit3','hit1','joint3','loc_reject','mech_reject']})
    table('known_subset.csv',[counts(l,m,v)for (l,m),v in selection.items()])
    coverage=[];bound_cases=[];strict=[]
    for (l,m),v in acc.items():
        raw=sum(q['hit3'] for q in v);pre=sum(q['screened']*q['hit3'] for q in v)
        strict.append(dict(layout=l,method=m,targets=len(v),hit3=raw,strict_hit3=pre,recovered_outside=raw-pre))
        for var,field in [('d','d'),('r','abs_r')]:
            spans=[];good=early=0
            for r in v:
                a=answers.get(key(r))
                if not r['valid_est'] or not a or not a[var+'025']:continue
                lo=float(a[var+'025']);hi=float(a[var+'975'])
                assert lo<=hi
                spans.append(hi-lo);cover=int(lo<=r[field]<=hi)
                good+=cover;early+=cover*r['screened']
                bound_cases.append(dict(id=r['id'],layout=l,method=m,param=var,screened=r['screened'],value=r[field],lo=lo,hi=hi,cover=cover))
            n=len(spans)
            coverage.append(dict(layout=l,method=m,param=var,targets=len(v),valid_est=n,mean_width=math.fsum(spans)/n if n else '',
                covered=good,conditional=good/n if n else '',screened_covered=early,end_to_end=early/len(v),final_coverage=good/len(v)))
    table('interval_summary.csv',coverage);table('interval_cases.csv',bound_cases);table('strict.csv',strict)
    held={(r['id'],r['member']):r for r in rows('heldback.csv')}
    group=defaultdict(Counter);peaks=defaultdict(float)
    cases={v['id']:v for v in truth};audit_fail=[]
    readings={(v['id'],v['member']):v for v in rows('issued.csv')}
    shape=load('profiles.npz');geo=[]
    for r in rows('probes.csv'):
        h=held[r['id'],r['member']]
        case=cases[r['id']]
        a,b=(int(case['di']),int(case['ri'])) if h['role']=='self' else (0,0)
        truth_index=6*a+b
        if r['status']!='simulated_missing' and truth_index not in unpack(r['support']):
            audit_fail.append(fail(r['id'],'support','true_state_excluded','rod='+r['member']+' true_key='+str(truth_index)+' '+r['status'],r['layout'],r['method']))
        if r['method'].endswith('_G'):
            measured=readings[r['id'],r['member']]
            z=(int(r['member'])-1,a,b,0,1)
            mid,quarter=(float(shape[k][z])for k in ['mid_mm','quarter_mm'])
            sine=abs(mid+math.sqrt(2)*quarter)/2
            Y,G=map(float,[measured['Y'],measured['G']])
            geo.append(dict(id=r['id'],layout=r['layout'],policy=r['method'].split('_')[0],member=r['member'],role=h['role'],
                mid_mm=mid,projected_mm=sine,measured_mid_mm=Y,fitted_mm=G,mid_abs=abs(Y-mid),fitted_abs=abs(G-mid),form_abs=abs(sine-mid)))
        k=(r['layout'],r['method'],h['role'])
        group[k][r['status']]+=1
        peaks[k]=max(peaks[k],abs(float(h['deltaN_C'])),abs(float(h['deltaN_W'])))
    cols=sorted(set().union(*group.values()))
    table('by_role.csv',[dict(layout=k[0],method=k[1],role=k[2],probes=sum(v.values()),max_abs_dN=peaks[k],
        positive=v['exclusive']+v['multiple_classes'],**{c:v[c]for c in cols})for k,v in group.items()])
    table('geometry.csv',geo)
    err=defaultdict(list)
    for r in geo:err[r['layout'],r['policy'],r['role']].append(r)
    table('geometry_summary.csv',[dict(layout=l,policy=m,role=role,n=len(v),
        **{k:math.fsum(x[k] for x in v)/len(v)for k in ['mid_abs','fitted_abs','form_abs']})for (l,m,role),v in err.items()])
    failures=audit_fail
    for row in rows('third.csv'):
        if row['result']=='worse':failures.append(fail(row['id'],'third','worse_than_healthy',row['delta_mm'],row['layout'],row['method']))
    for row in bound_cases:
        if not row['cover']:failures.append(fail(row['id'],'interval','missed_interval',row['param'],row['layout'],row['method']))
    for name in ['prepare','node','meter','infer','third']:
        failures.extend(r for r in rows(name+'_errors.csv') if r['method']!='known_node' or r['id'] in known)
    failures.extend(out['score_failures.csv'])
    table('failures.csv',failures,failkeys)
    table('failure_counts.csv',[dict(layout=l,method=m,stage=s,reason=r,n=n)for (l,m,s,r),n in
        sorted(Counter((str(v['layout']),v['method'],v['stage'],v['reason'])for v in failures).items())])
    print(len(out['scored.csv']),len(failures),Counter(r['reason']for r in failures))
