"""Bind the complete submissions, negative outcomes and evaluation mappings before any scores."""
def main():
    assert g==0
    fixed={}
    index=[]
    for stage,n in [('known',12),('submit',40)]:
        for i in G:
            confirm(stage,i)
            t=ticket(stage,i)
            r=obj(t)
            fixed[key(t)]=sha(t)
            fixed.update(r['outputs'])
            pred=rows(get(stage,i,'submission.csv'))
            pool=rows(get(stage,i,'pools.csv'))
            assert len(pool)==n and len(pred)==11*n
            assert len({(s['method'],s['j']) for s in pred})==n*11
            for s in pred:
                p=pool[int(s['j'])]
                assert s['j']==p['j']
                assert set(filter(None,s['issued'].split('|')))<=set(p['pool'].split('|'))
                assert 0<=float(s['d_hat'] or '0')<=.8 and bool(s['member_hat'])==bool(s['d_hat'])
                assert not s['member_hat'] or s['member_hat']==s['issued'].split('|')[0]
                assert s['failed'] in ('0','1')
            index.append(dict(stage=stage,g=i,receipt=sha(t),submission=sha(get(stage,i,'submission.csv')),
                 traces=sha(get(stage,i,'traces.csv')),n=n,outputs=len(pred),
                 failed=sum(int(r['failed']) for r in pred),saved=r['at']))
    table(W/'submission_index.csv',index)
    dump('fixed.json',dict(at=now(),files=fixed))
