"""Conformance tests use artificial repeated packets with no independent statistical content."""
import copy
def main():
    batches=[rows(L/'native_fields.csv'),rows(L/'limit_fields.csv'),rows('supplement_fields.csv')]
    raw={str(i)+'/'+q['case']:q for i,group in enumerate(batches,1) for q in group}
    matched=rows('matched.csv');report=[]
    def sample(m,method,n,ref='shared',rho=0.,noise=1):
        j=int(m['member']);e=env[j]
        sensor=method=='F'
        refs={'force_source':'independent_sensor_simulation' if sensor else 'unused','force_bound_N':50 if sensor else None,
            'model_record':'simulation','drift_record':'assumed','unload_record':'simulated_zero','covariance_record':'assumed',
            'calibration':'assumed','load_record':'simulated_loads'}
        frames=[]
        for i in range(1,n+1):
            for ld in (['Z','C06','WX'] if ref=='shared' else ['Z','C06','Z2','WX']):
                k=f'{ld}-{i}'
                if ld.startswith('Z'):
                    v=[0.]*5;bs=None
                else:
                    b=raw[m['left' if ld=='C06' else 'right']]
                    p=float(b['plus_ue']);q=float(b['minus_ue'])
                    a=float(b['initial_plus_mm']);d=float(b['initial_minus_mm'])
                    center=(p*a+q*d)/(a+d)
                    v=[p,q,center,center,float(b['reaction_N'] if sensor else b['dx_mm'])]
                    bs=('Z2-' if ref=='fresh' and ld=='WX' else 'Z-')+str(i)
                frames.append(dict(id=k,cycle=i,load='zero' if ld.startswith('Z')else ld,baseline=bs,readings=v,qc='ok'))
        return dict(purpose='synthetic_check',specimen='SIMULATED',member=j,
            end_nodes=[int(e['node1']),int(e['node2'])],gauge_m=[float(e['gauge_start_m']),float(e['gauge_end_m'])],
            azimuth_deg=[0,90],method=method,reference=ref,cycles=n,round_corr_upper=rho,noise=noise,assurance=refs,frames=frames,
            position=[float(m['Y']),0.],geometry_frame='C06-1')
    def test(name,p,expected,mechanism=None):
        v=inspect_packet(p,R)
        ok=v['status']==expected and v['mechanism']==mechanism
        report.append(dict(name=name,status=v['status'],expected=expected,mechanism=v['mechanism'],expected_mechanism=mechanism,
            net_gap_ue=v.get('net_gap_ue',''),cost=v.get('cost',''),ok=int(ok)))
        assert ok,(name,expected,v)
        return v
    examples={}
    for m in matched:
        j=int(m['member'])
        kind=('BM' if float(m['d']) else 'B') if float(m['r']) else ('M' if float(m['d'])else 'H')
        for s,n in [('V',5),('F',3)]:
            packet=sample(m,s,n)
            v=inspect_packet(packet,R)
            assert abs(v['statistic_ue']-float(m[s]))<1.e-9 and abs(v['position_mm']-float(m['Y']))<1.e-9
            assert kind in v['possible']
            if j==322:assert v['status']=='conditional' and v['mechanism']==kind
            else:assert v['mechanism'] is None and v['status'] in ('inadequate_budget','overlap')
            if j==322 and m['mesh']=='128' and float(m['factor'])==.99:
                examples[s]=(packet,m)
                dump('example_'+s+'.json',packet)
    p,m=examples['V'];f,_=examples['F']
    test('shared5',p,'conditional','BM')
    test('reaction3',f,'conditional','BM')
    test('reaction2',sample(m,'F',2),'inadequate_budget')
    test('reaction3_rho_10',sample(m,'F',3,rho=.1),'conditional','BM')
    test('fresh10',sample(m,'V',10,'fresh'),'conditional','BM')
    test('fresh9',sample(m,'V',9,'fresh'),'inadequate_budget')
    test('shared4',sample(m,'V',4),'inadequate_budget')
    test('shared5_rho_01',sample(m,'V',5,rho=.01),'inadequate_budget')
    test('shared8_rho_10',sample(m,'V',8,rho=.1),'inadequate_budget')
    test('shared9_rho_10',sample(m,'V',9,rho=.1),'conditional','BM')
    test('double20',sample(m,'V',20,noise=2),'conditional','BM')
    test('double19',sample(m,'V',19,noise=2),'inadequate_budget')
    # A witness of interval overlap, not a claim that both continuum mechanics states produce these readings exactly.
    b=[v for v in rows('support.csv') if v['member']=='322' and float(v['r'])==.02 and float(v['d'])in [0,.1]]
    hit=next(v for v in rows('results.csv') if v['method']=='V' and v['member']=='322' and v['cycles']=='4' and v['round_corr']=='0')
    lo,hi=[max(float(q['Vlo']) for q in b)-float(hit['V_pad']),min(float(q['Vhi']) for q in b)+float(hit['V_pad'])]
    yl,yh=[max(float(q['Ylo']) for q in b)-float(hit['Y_pad']),min(float(q['Yhi']) for q in b)+float(hit['Y_pad'])]
    assert hi>=lo and yh>=yl
    q=sample(m,'V',4)
    for fr in q['frames']:
        if fr['load']=='WX':
            for k in range(4):fr['readings'][k]+=(lo+hi)/2-float(m['V'])
    q['position']=[(yl+yh)/2,0.]
    v=test('two_explanations',q,'overlap')
    assert v['possible']==['B','BM']
    dump('example_overlap.json',q);dump('overlap.json',dict(V=[lo,hi],Y=[yl,yh],result=v))
    # Pair cancellation, cross-frame handling, and invariance to ordering and a rotation of 90 degrees.
    q=copy.deepcopy(p)
    for x in q['frames']:
        if x['load']=='zero':x['readings']=[1,2,3,4,.003]
        x['readings'][:4]=x['readings'][2:4]+x['readings'][:2]
    q['frames'].reverse();q['position'].reverse();q['azimuth_deg']=[90,180]
    v=test('rotation_baseline_order',q,'conditional','BM')
    assert abs(v['statistic_ue']-float(m['V']))<1e-10
    q=sample(m,'V',10,'fresh')
    for x in q['frames']:
        if x['id'].startswith('Z2-'):x['readings']=[.01]*4+[0.]
    v=test('fresh_zero_changed',q,'conditional','BM')
    assert abs(v['statistic_ue']-float(m['V'])+.01)<1e-9
    cases=[
        ('extra_truth','unexpected_or_missing_fields',p,lambda a:a.update(true_d=.1)),
        ('bad_zero','baseline_id',p,lambda a:a['frames'][1].update(baseline='none')),
        ('cross_round','baseline_id',p,lambda a:a['frames'][1].update(baseline='Z-2')),
        ('reuse','baseline_reuse',sample(m,'V',10,'fresh'),lambda a:a['frames'][3].update(baseline='Z-1')),
        ('wrong_end','physical_ends',p,lambda a:a['end_nodes'].reverse()),
        ('moved','physical_segment',p,lambda a:a.update(gauge_m=[1,1.1])),
        ('tilt','diameters',p,lambda a:a.update(azimuth_deg=[0,88])),
        ('qc','bad_qc',p,lambda a:a['frames'][1].update(qc='missing')),
        ('no_ending','frame_count',p,lambda a:a['frames'].pop()),
        ('reused_id','frame_id',p,lambda a:a['frames'][1].update(id='Z-1')),
        ('not_real','nonfinite_or_wrong_type',p,lambda a:a['position'].__setitem__(0,float('nan'))),
        ('same_load','repeated_load',p,lambda a:a['frames'][2].update(load='C06')),
        ('wrong_y','chord_reference',p,lambda a:a.update(geometry_frame='WX-1')),
        ('range','outside',p,lambda a:a.update(position=[500.,0.])),
        ('no_calibration','missing_review',p,lambda a:a['assurance'].update(calibration='')),
        ('force_substitution','independent_force_required',f,lambda a:a['assurance'].update(force_source='nominal')),
        ('force_precision','independent_force_required',f,lambda a:a['assurance'].update(force_bound_N=51)),
        ('common_bias','force_outside',f,lambda a:[v['readings'].__setitem__(4,1e7+v['readings'][4]) for v in a['frames'] if v['load']!='zero']),
        ('bad_force_zero','zero_channel',f,lambda a:a['frames'][0]['readings'].__setitem__(4,100)),
        ('end_bad_units','end_range',p,lambda a:a['frames'][2]['readings'].__setitem__(4,500)),
        ('lost_corr','covariance',p,lambda a:a.update(round_corr_upper=-.1)),
        ('unsupported_real','research_only',p,lambda a:a.update(purpose='certify_structure'))]
    for name,expected,base,fn in cases:
        q=copy.deepcopy(base);fn(q);test(name,q,expected)
    table('tests.csv',report);table('failures.csv',[r for r in report if not r['ok']],list(report[0]))
    dump('interface.json',dict(numerical_fields=2*len(matched),tests=len(report),correct_rejections=sum(r['expected']!='conditional'for r in report),failed=0))
    print('checked',len(report),'rules,',2*len(matched),'paired synthetic packets')
