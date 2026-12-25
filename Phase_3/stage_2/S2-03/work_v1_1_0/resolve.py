"""Resolve already committed aliases, then seal the complete 25,200 row table before scoring."""
def main():
    frozen=obj(bound('freeze','commit.json'))
    for k,h in frozen['outputs'].items():pin(ROOT/k,h)
    assert frozen['frozen_original']==original['submitted.csv']
    key0=lambda r:(r['g'],r['cfg'],r['j'])
    oldpred={key0(v):v for v in rows(base('submitted.csv')) if v['cfg']==v['ref']}
    fresh={key0(v):v for v in rows(W/'fresh.csv')}
    oldcut={(r['g'],r['cfg']):r for r in rows(base('cuts.csv'))}
    current={(r['g'],r['cfg']):r for r in rows(W/'cuts.csv')}
    resolved=[]
    for b in rows(W/'bindings.csv'):
        prev=b['source']=='1.0.0'
        ref=(b['g'],b['ref'],b['j'])
        v=(oldpred if prev else fresh)[ref]
        c=(oldcut if prev else current)[ref[:2]]
        assert c['model_id']==b['model_id'] and c['alias']=='0'
        assert v['cut']==b['cut']==c['cut'] and v['input_sha']==b['input_sha']
        resolved.append(dict(v,**{k:b[k] for k in ('cfg','rate','arm','noise')}))
    assert len(resolved)==25200
    table(W/'submitted.csv',resolved)
    dump(W/'submission.json',dict(version=V,at=now(),committed_at=frozen['at'],records=len(resolved),
                  commit_sha=inputs[key(W/'commit.json')],submitted_sha=writes[key(W/'submitted.csv')]))
