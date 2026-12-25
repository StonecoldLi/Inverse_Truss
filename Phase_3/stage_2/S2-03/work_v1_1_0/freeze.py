"""Commit new decisions and exact immutable 1.0.0 references before reading old predictions."""
def main():
    for i in G:pin(ticket('submit',i))
    counts={}
    for name in ('fresh','bindings','repeats','online','prep','probes'):
        vals=[r for i in G for r in rows(get('submit',i,name+'.csv'))]
        counts[name]=len(vals)
        if name=='bindings':
            assert len({(v['g'],v['cfg'],v['j']) for v in vals})==len(vals)==25200
            assert sum(v['alias']=='0' for v in vals)==counts['fresh']
        if name=='repeats':
            assert len({v['frame_sha'] for v in vals})==len(vals)==2400
        table(W/(name+'.csv'),vals)
    assert counts['fresh']==counts['online']==40*counts['prep']==40*counts['probes']
    for f,stream in [('cuts',1),('null_check',2)]:
        v=[v for i in G for st in ('cal10','calx') for v in rows(get(st,i,'lines.csv')) if int(v['stream'])==stream]
        assert len(v)==630
        table(W/(f+'.csv'),v)
    dump(W/'commit.json',dict(version=V,at=now(),counts=counts,outputs=dict(writes),
         frozen_original=original['submitted.csv'],base_manifest=rules['original']))
