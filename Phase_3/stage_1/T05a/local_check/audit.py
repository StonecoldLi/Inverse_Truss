"""Cross-table checks and static offline dashboard. Use the experimental results only for research."""
def main():
    counts={}
    for folder,label in [('parallel','b13ba236cd7cdbba3525ed3f0bd5a213bc4f7cd84da093d2b50f16de38320c2e'),('ode_check','00ce20ad4b6497cd0ed548546dd22f02c6acad6ac6eccdd99b34f542a1356a50')]:
        index=R/folder/'manifest.csv'
        assert sha(index)==label
        for v in rows(index):
            f=index.parent/(v.get('file') or v.get('path'))
            assert sha(f)==v['sha256'] and f.stat().st_size==int(v['bytes'])
        counts[folder]=len(rows(index))
    for t,n in [('states',9216),('joint_extra',1800),('midpoint',1512)]:
        a=rows(t+'.csv')
        assert len(a)==n and all(v['valid']=='1' and float(v['peak'])<.002 for v in a)
        counts[t]=n
    for n,t in [(18432,'convergence'),(3600,'extra_convergence'),(3024,'midpoint_convergence')]:
        a=rows(t+'.csv')
        assert len(a)==n and all(v['ok']=='1' and int(v['stations'])==8 for v in a)
        counts[t]=n
    assert not any(rows(n+'.csv') for n in ['failures','extra_failures','midpoint_failures'])
    fixed=rows('results.csv')
    detailed=rows('fixed_groups.csv')
    for v in fixed:
        key=v['scenario']
        subset=[q for q in detailed if q['scenario']==key]
        assert len(subset)==len({(t['member'],t['d'],t['ratio'],t['load']) for t in subset})==320
        for t in ['aligned','two','position','hidden','hidden_position']:
            assert sum(float(q[t])>float(v['sd_scale']) for q in subset)==int(v[t])
    counts['group_rows']=len(fixed)
    assert all(v['outside']=='0' for v in rows('band_check.csv'))
    assert all(v['checks']=='1' for v in rows('native_fields.csv'))
    assert all(v['grid_ok']=='1' for v in rows('native_compare.csv'))
    assert json.loads((R/'pair_checks.json').read_bytes())['allowance']==errors().tolist()
    native=json.loads((R/'native_summary.json').read_bytes())
    assert native['steps']==4608 and native['ok']==144
    second=json.loads((R/'limit_summary.json').read_bytes())
    tight=json.loads((R/'limit_validation.json').read_bytes())
    assert second['steps']==640 and second['ok']==20 and second['mesh_ok']==70
    assert tight['inside']==tight['side']==10 and tight['nominal_guard_sufficient']
    assert tight['source_limits_sha']==sha(R/'balance_limits.csv') and tight['box_sha']==sha(R/'balance_boxes.csv')
    assert len(rows('load_pairs.csv'))==144 and len(rows('round_dependence.csv'))==378
    receipt=json.loads((R/'validation.json').read_bytes())
    assert receipt['native_pairs']==receipt['balance_matches']==receipt['three_readout_matches']==12
    data=rows('balance_limits.csv')
    assert len(data)==1440
    assert len({tuple(q[k] for k in ['member','eta','multiplier','noise','reference','dependence','drift','z']) for q in data})==len(data)
    ode=json.loads((R/'ode_check/results.json').read_bytes())
    chk=[r for r in rows('ode_check/checks.csv') if r['scope']=='all']
    assert len(chk)==len({v['quantity'] for v in chk})==ode['quantities']
    assert not ode['failed'] and all(int(v['passed'])==int(v['n'])==ode['states']==counts['states'] for v in chk)
    counts['independent_terminal_values']=sum(int(v['passed']) for v in chk)
    shown=format(counts['independent_terminal_values'],',')
    assert shown in (R/'README.md').read_text(encoding='utf8')
    report=(R/'report.tpl').read_text(encoding='utf8').replace('@@COUNT@@',shown)
    keys='member eta multiplier noise reference dependence drift z signal_gap cycles total_reads margin_at_n_ue'.split()
    payload=dict(fixed=fixed,native=native,extra=second,cases=[{k:v[k] for k in keys} for v in data])
    html=report.replace('@@DATA@@',json.dumps(payload,separators=(',',':'),allow_nan=False))
    assert '@@' not in html and shown in html
    save('report.html',html.encode('utf8'))
    summary=dict(checked=counts,native=native,validation=receipt,extra=second,extra_validation=tight,controls=576,
       report=sha(R/'report.html'),computed={k:sha(R/(k+'.csv')) for k in ['results','protocol','conditional_protocol','extra_conditional_protocol','band_protocol','balance_limits','native_fields']})
    dump('audit.json',summary)
    print(counts)
