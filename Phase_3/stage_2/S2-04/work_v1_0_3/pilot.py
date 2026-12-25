def main():
    for n in ('plan.md','engine.py','reproduction.md'):get(n)
    for n in ('plan.md','engine.py','run.py','compare.py','verify.py','release.py'):get(n,V)
    r=rows('artifacts/submit/g25/submission.csv')
    t=rows('artifacts/submit/g25/traces.csv')
    assert len(r)==440 and len({(a['j'],a['method']) for a in r})==440
    d=group(t,'j branch candidate')
    assert len(d)==40*3*10
    for records in d.values():
        assert 1<=len(records)<=5 and float(records[0]['before'])==.05
        assert all(int(v['step'])==u+1 and float(v['r_before'])>=float(v['r_after']) for u,v in enumerate(records))
    for a in r:
        if a['step']=='0' or a['member_hat']=='':continue
        v=[z for z in d[a['j'],a['branch'],a['member_hat']] if int(z['step'])<=int(a['step'])][-1]
        assert a['d_hat']==v['after']
    dump('pilot.json',dict(g=25,rows=len(r),trace_rows=len(t),candidate_paths=len(d),ok=True))
