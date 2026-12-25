"""S_half matching is out of sample by load only. Never change the submitted predictions."""
def main():
    for f in ('submission','meter_commit','request_commit','node_commit'):verify(f+'.json')
    g=load('graph.npz')
    with np.load(take(X),allow_pickle=False) as raw:
        f=raw['H__basis__S_half_F'].ravel()[g['free']]
    b=g['B'];k=g['k']
    u=np.linalg.solve((b.T*k)@b,f)
    N=k*(b@u)
    a=compute(rows(S/'T05a/source/members.csv'),N[:,None],g['rest'],[1.])
    pack('third_profiles.npz',**a)
    dx=a['dx_mm'][...,0,0]-1000*N[:,None,None]/k[:,None,None]
    D=dx[...,None]*g['T'][g['zz']].T[:,None,None,:]
    ok=a['valid'][...,0,0].astype(bool)
    z=u[g['zz']]*1000
    h=np.zeros_like(z)
    rms=lambda v:float(np.sqrt(np.mean(v*v)))
    def project(v,B):return float(np.linalg.norm(v-B@np.linalg.lstsq(B,v,rcond=None)[0])/np.linalg.norm(v))
    def vec(j,d,r):
        if j==0:return h
        if not ok[j-1,d,r]:raise ValueError((j,d,r))
        return D[j-1,d,r]
    t={v['id']:v for v in rows('truth.csv')}
    out=[];errors=[];sums=defaultdict(list)
    for key in np.argwhere(~ok):errors.append(fail('','third','beam_key',ids(key)))
    for row in rows('submitted.csv'):
        case=row['id'];v=t[case];m=row['method'];l=row['layout']
        if m=='known_node' and v['known']!='1':continue
        j=int(v['member']);i=int(row['first']) if row['d']!='' and row['r']!='' else 0
        hit=bool(j and int(row['alarm']) and not int(row['locref']) and j in unpack(row['top']))
        grp='healthy' if not j else ('hit3' if hit else ('wrong_location' if int(row['alarm']) else 'missed_alarm'))
        arow=dict(id=case,layout=l,method=m,group=grp,estimate_member=i,healthy_fallback=int(i==0))
        try:
            if v['valid']!='1':raise ValueError('invalid_truth')
            atrue=vec(j,int(v['di']),int(v['ri']))
            y=vec(i,cfg['d'].index(float(row['d'])),cfg['r'].index(float(row['r']))) if i else h
            baseline=rms(atrue);diff=rms(atrue-y);total=rms(atrue+z)
            change=baseline-diff
            status='better' if change>1e-9 else 'worse' if change< -1e-9 else 'tie'
            arow.update(result=status,total_mm=total,increment_mm=baseline,total_error_mm=rms((z+atrue)-(z+y)),
                increment_error_mm=diff,healthy_error_mm=baseline,delta_mm=change,max_abs_mm=float(abs(atrue-y).max()),
                relative_total=diff/total if total else '',relative_increment=diff/baseline if baseline>1e-9 else '')
        except (IndexError,ValueError,ArithmeticError) as e:
            errors.append(fail(case,'third','unavailable',repr(e),l,m))
            arow.update(result='failed',total_mm='',increment_mm='',total_error_mm='',increment_error_mm='',healthy_error_mm='',delta_mm='',max_abs_mm='',relative_total='',relative_increment='')
        out.append(arow)
        for group in [grp,'all']+(['targets'] if j else []):sums[l,m,group].append(arow)
    summary=[]
    for (l,m,name),v in sums.items():
        n=Counter(r['result'] for r in v)
        good=[r for r in v if r['result']!='failed']
        summary.append(dict(layout=l,method=m,group=name,n=len(v),better=n['better'],tie=n['tie'],worse=n['worse'],failed=n['failed'],
            fallback=sum(q['healthy_fallback']for q in v),
            **{s:math.fsum(q[s] for q in good)/len(good) if good else '' for s in ['total_mm','increment_mm','total_error_mm','increment_error_mm','healthy_error_mm','delta_mm']}))
    table('third.csv',out);table('third_summary.csv',summary);table('third_errors.csv',errors,failkeys)
    dump('third.json',dict(submission=sha(R/'submission.json'),load=cfg['holdout'],dofs=len(z),valid=int(ok.sum()),total=int(ok.size),
        load_projection=project(f,g['fc']),Z_projection=project(z,g['u'][g['zz']]),nominal_rms_mm=rms(z),rows=len(out),errors=len(errors)))
    print(readj('third.json'))
