"""Additional numerical contrast at the pre-existing limiting amplitudes. Never refit any cutoff."""
def confirm():
    summary=json.loads((R/'limit_summary.json').read_bytes())
    assert summary['steps']==640 and summary['ok']==summary['n']==20 and summary['mesh_ok']==70
    rules=[r for r in rows('balance_limits.csv') if r['member']=='322' and r['eta']=='0.01' and r['multiplier']=='1.0'
        and r['noise']=='1' and r['reference']=='shared' and r['dependence']=='independent' and r['drift']=='1'
        and r['z'].startswith('2.575')]
    assert len(rules)==1
    rule=rules[0];c=float(rule['coefficient'])
    limits={float(r['d']):r for r in rows('balance_boxes.csv') if r['member']=='322' and r['eta']=='0.01'
          and r['multiplier']=='1.0' and float(r['bow'])==.02}
    assert len(limits)==3
    pairs=defaultdict(dict)
    for r in rows('limit_fields.csv'):
        assert r['member']=='322' and float(r['ratio'])==.02 and r['alpha']=='0'
        key=int(r['n']),float(r['d']),float(r['factor'])
        assert r['load'] not in pairs[key]
        p=float(r['initial_plus_mm']);q=float(r['initial_minus_mm'])
        a=float(r['plus_ue']);b=float(r['minus_ue'])
        center=(p*a+q*b)/(p+q)
        assert abs(center-float(r['axial_int_m'])*2e9/(p+q))<1.e-8
        pairs[key][r['load']]=dict(case=r['case'],m=(a+b+2*center)/4,dx=float(r['dx_mm']),
                                   radius=1000*float(r['L'])*float(r['ratio'])+float(r['dy_mm']))
    out=[]
    for (n,d,z),loads2 in pairs.items():
        assert set(loads2)=={'C06','WX'}
        a=loads2['C06'];b=loads2['WX']
        axial=b['m']-a['m'];dx=b['dx']-a['dx'];V=axial+c*dx
        h=limits[d];y=a['radius']
        inside=min(float(h['high'])-V,V-float(h['low']))
        geo=min(float(h['yhi'])-y,y-float(h['ylo']))
        bound=abs(V-float(rule['mid_ue']))-float(rule['z'])*float(rule['contrast_sd'])/math.sqrt(5)-(1+.002*c)
        out.append(dict(n=n,d=d,factor=z,C06=a['case'],WX=b['case'],axial_ue=axial,delta_mm=dx,
             corrected_ue=V,mid_mm=y,inside_box_ue=inside,inside_box_mm=geo,clearance_vs_midpoint_ue=bound,
             in_box=int(inside>=0 and geo>=0),side_agrees=int((V>float(rule['mid_ue']))==(d>0) and y>float(rule['mid_y_mm']))))
    assert len(out)==10
    table('limit_contrasts.csv',out)
    allowance=json.loads((R/'pair_checks.json').read_bytes())['allowance']
    cap=dict(zip(['dx_mm','dy_mm','mid_mm','plus_ue','minus_ue','mean_ue','diff_ue'],allowance))
    ratios={k:v/cap[k] for k,v in summary['allowances'].items() if k in cap}
    assert len(ratios)==6
    margins={}
    for mesh in (64,128):
        a=next(t for t in out if t['n']==mesh and t['factor']==1.01)
        b=next(t for t in out if t['n']==mesh and t['factor']==.99)
        assert a['d']==0 and b['d']==.1
        margins[mesh]=b['corrected_ue']-a['corrected_ue']
    report=dict(outcomes=len(out),inside=sum(v['in_box'] for v in out),side=sum(v['side_agrees'] for v in out),
        fractions=ratios,nominal_guard_sufficient=max(ratios.values())<=1.,contrast_ue=margins,
        source_limits_sha=sha(R/'balance_limits.csv'),box_sha=sha(R/'balance_boxes.csv'))
    dump('limit_validation.json',report)
    print(report)
    assert report['inside']==report['side']==10 and report['nominal_guard_sufficient']
confirm()
