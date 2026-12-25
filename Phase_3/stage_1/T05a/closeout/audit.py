"""Evidence linkage, count signed rival pairs, and compute admissible sensor limits analytically."""
def main():
    prov=[]
    for i,session in enumerate(['batch_20261223_180641_759375','limitbatch_20261223_183056_928137','launch_20261223_193208_785890'],1):
        f=(L if i<3 else R)/'logs'/session/'session.json'
        if i<3:take(f)
        logdata=json.loads(f.read_bytes())
        assert logdata['ok'] and logdata['released'] and logdata['exit']==0
        for fn,expect in logdata['code'].items():
            src=(L if i<3 else R/'launch_sources')/fn
            if i<3:take(src)
            status='matches_launch' if sha(src)==expect else 'missing_historical_version'
            if i==2 and fn=='native.py':
                extra=b"        if limit_run:source(R/'limitproof.py')\n"
                old=src.read_bytes()
                assert old.endswith(extra)
                restored=old[:-len(extra)]
                assert hashlib.sha256(restored).hexdigest()==expect
                save('recovered_limit_native.py.txt',restored)
                status='restored_exact'
            prov.append(dict(batch=i,file=fn,launch_sha=expect,checked_sha=sha(src),status=status,session=session))
    missing=[(q['batch'],q['file']) for q in prov if q['status']=='missing_historical_version']
    assert sorted(missing)==[(1,'native.py'),(1,'run.py')]
    table('provenance.csv',prov)
    assert len(rows('support.csv'))==90
    assert len(rows('matched.csv'))==58 and len(rows('reversal.csv'))==12
    assert not rows('failures.csv')
    nc=json.loads((R/'native_check.json').read_bytes())
    assert nc['total']['ok']==200 and nc['total']['mesh_ok']==700
    uniform=rows('uniform.csv')
    out=[];precision=[]
    z=NormalDist().inv_cdf(.995)
    results=rows('results.csv')
    assert len(results)==len({tuple(q[t] for t in ['member','method','noise','reference','cycles','round_corr'])for q in results})==440
    for m in cfg['members']:
        a=[q for q in rows('support.csv') if int(q['member'])==m and q['second']=='WX']
        signed=[(q,s) for q in a for s in ([1,-1] if float(q['r']) else [0])]
        rivals=[(u,v)for u,v in itertools.combinations(signed,2)if u[0]['kind']!=v[0]['kind']]
        assert len(signed)==33 and len(rivals)==292
        c=float(a[0]['coef']);u=float(a[0]['ue_per_N'])
        p=next(q for q in uniform if int(q['member'])==m and q['method']=='reaction0')
        g=float(p['direct_gap']);gb=float(p['reversed_gap'])
        for n in sorted(set([2,3,4,5,8,9]+([43,44] if m==47 else []))):
            for corr in (0,.01,.1):
                base=max(g,gb);w=math.sqrt((1+(n-1)*corr)/n)
                width=2*z*float(p['sd'])*w
                remaining=base-width
                crit=((base-4*u*50)/(2*z*float(p['sd'])))**2 if base>4*u*50 else 0
                precision.append(dict(member=m,cycles=n,cost=n*15+2,rho=corr,margin_with_50N=remaining-4*u*50,
                        allow_N_strict=remaining/(4*u) if remaining>0 else '',pass_50N=int(remaining>4*u*50),
                        rho_strict_with_50N=(n*crit-1)/(n-1) if crit>1/n else ''))
        for r in results:
            if int(r['member'])!=m:continue
            method=r['method']
            channels={'V':'VY','reaction0':'FY','reaction50':'FY','raw':'UY','both50':'VFY'}[method]
            n=int(r['cycles']);rho=float(r['round_corr'])
            shared=r['reference']=='shared'
            frames=3 if shared else 4
            # Load-frame transform [C-0,W-0] and [-1,1], with common zero covariance.
            mix=np.array([[-1,1,0],[-1,0,1]]) if shared else np.array([[-1,1,0,0],[0,0,-1,1]])
            op=np.array([-1,1])@mix
            assert int(op@op)==(2 if shared else 4)
            sd=5*int(r['noise'])
            C=sd**2*(.9*np.eye(4)+.1*np.ones((4,4)))
            su=np.ones(4)@C@np.ones(4)/16
            var=(op@op)*(1+(n-1)*rho)/n
            pad={'U':1+z*math.sqrt(var*su),
                'V':1+c*.002+z*math.sqrt(var*(su+(c*sd*.004)**2)),
                'F':1+(0 if method=='reaction0' else 100*u)+z*math.sqrt(var*su),
                'Y':math.sqrt(2)*.01*sd*z}
            for k in channels:
                if k!='U':assert abs(pad[k]-float(r[k+'_pad']))<1e-9
            edges=[];bad=set()
            for ((b,i),(t,j)) in rivals:
                if all(max(float(b[k+'lo']),float(t[k+'lo']))<=min(float(b[k+'hi']),float(t[k+'hi']))+2*pad[k] for k in channels):
                    edges.append((b['kind'],t['kind']))
                    for v,sign in [(b,i),(t,j)]:bad.add((float(v['d']),float(v['r'])*sign))
            groups=sum(not any(q in bad for q in [(0,0),(d,0),(0,q0),(d,q0)]) for d in (.1,.25) for q0 in [.001,.002,.005,.01,.02,-.001,-.002,-.005,-.01,-.02])
            assert (33-len(bad),groups,6-len(set(tuple(sorted(k)) for k in edges)))==(int(r['states']),int(r['groups']),int(r['pairs']))
            out.append(dict(**r,passed_signed=292-len(edges),overlaps=len(edges),total_signed=292))
    table('signed.csv',out);table('force_precision.csv',precision)
    assert len(rows('states_certified.csv'))==18*len(results)
    short=[dict(member=m,method=v['method'],round_corr=v['round_corr'],cycles=v['cycles'],reads=v['reads'],
              pairs=v['passed_signed'],states=v['states'],groups=v['groups']) for m in cfg['members'] for v in out if int(v['member'])==m and
              v['reference']=='shared' and v['noise']=='1' and v['method'] in ('V','reaction50') and
              (v['cycles'] in ('3','4','5','8','9') or (m==47 and v['cycles'] in ('43','44')))]
    table('summary.csv',short)
    views=[]
    for r in out:
        if r['method'] not in ('V','reaction50'):continue
        u=next(q for q in uniform if q['member']==r['member'] and q['method']==r['method'])
        w=math.sqrt(float(r['round_corr'])+(1-float(r['round_corr']))/int(r['cycles']))
        w*=int(r['noise'])*(1 if r['reference']=='shared' else math.sqrt(2.))
        margin=float(u['best_gap'])-2*z*float(u['sd'])*w
        if margin>0:assert r['passed_signed']==292
        views.append(dict(margin=margin,**{t:r[t]for t in 'member method cycles round_corr reference noise reads passed_signed states groups'.split()}))
    assert len(views)==176
    html=(R/'report.tpl').read_text(encoding='utf8').replace('@@DATA@@',json.dumps(views,allow_nan=False,separators=(',',':')))
    save('report.html',html.encode('utf8'))
    report=dict(historical_inputs_missing=missing,actual_sensor_data=0,conditions=len(results),signed_pair_checks=len(results)*292,
        measurements=json.loads((R/'interface.json').read_bytes()),native=nc['total'],independent_graphs=1,known_members=4)
    dump('audit.json',report)
    print(report)
