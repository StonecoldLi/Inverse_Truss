"""Read the actual cumulative timings. Ratios formed within model before aggregation."""
from pathlib import Path
from collections import defaultdict
import argparse, csv, statistics as st
import numpy as np, hashlib
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:yield from csv.DictReader(fp)
def save(p,a):
    with p.open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.DictWriter(fp,list(a[0]));wr.writeheader();wr.writerows(a)
def run(p):
    z=defaultdict(list)
    for k in read(p/'raw.csv'):
        z[k['g'],int(k['menu']),k['output'],int(k['prefix']),k['method']].append(float(k['ms']))
    checks={(k['g'],int(k['menu']),k['output'],k['method']):k for k in read(p/'checks.csv')}
    assert all(q['passed']=='1' for q in checks.values())
    for q in read(p/'input_hash.csv'):
        a=p/'inputs'/(q['g']+'_'+q['menu']+'.npz')
        assert hashlib.sha256(a.read_bytes()).hexdigest()==q['sha256']
    models=sorted({key[0] for key in z})
    assert len(z)==len(models)*16*33
    assert len(set(len(a) for a in z.values()))==1
    if len(models)==30:assert min(len(a) for a in z.values())>=7
    rows=[];groups=defaultdict(list)
    for g,m,out,n in sorted({key[:4] for key in z}):
        arms=['R','H'] if not m else ['loads','stations','cache']
        times={k:st.median(z[g,m,out,n,k]) for k in arms}
        r=checks[g,m,out,arms[0]];o=int(r['observed'])
        for k in arms:assert o==int(checks[g,m,out,k]['observed'])
        if not m:
            pairs=[('R','H')]
        else:
            choice='loads' if m+2<=o else 'stations'
            times['auto']=times[choice];times['best']=min(times['loads'],times['stations'])
            pairs=[('loads','stations'),('cache','auto'),('auto','best')]
        for a,b in pairs:
            first=times[a];second=times[b]
            q=dict(g=g,menu=m,output=out,batches=n,states=n*32,before=a,after=b,observed=o,
                 first_ms=first,second_ms=second,ratio=first/second,faster=int(first>second),
                 choice=choice if m else '',chosen_is_fast=int(times['auto']==times['best']) if m else '',
                 bytes=r['table_bytes'])
            rows.append(q)
            groups[m,out,n,a,b].append(q)
    save(p/'models.csv',rows)
    summary=[];sample=np.random.default_rng(801225).integers(0,len(models),(10000,len(models)))
    for (m,o,n,a,b),v in groups.items():
        assert len(v)==len(models) and [r['g'] for r in v]==models
        ratios=np.array([x['ratio'] for x in v])
        pct=np.quantile(np.median(ratios[sample],axis=1),[.025,.975])
        summary.append(dict(menu=m,output=o,batches=n,states=32*n,before=a,after=b,models=len(v),
              first_ms=st.median(r['first_ms'] for r in v),second_ms=st.median(r['second_ms'] for r in v),
              ratio=st.median(ratios),low=pct[0],high=pct[1],faster=sum(t['faster'] for t in v),
              selected_fast=sum(t['chosen_is_fast'] for t in v) if m else '',
              max_ratio=max(ratios),min_ratio=min(ratios)))
    save(p/'summary.csv',summary)
    save(p/'reported.csv',[k for k in summary if k['batches'] in [0,1,4,16,32]])
    print(len(models),'grids;',len(rows),'paired rows;',len(summary),'summaries')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path)
    run(cli.parse_args().out)

