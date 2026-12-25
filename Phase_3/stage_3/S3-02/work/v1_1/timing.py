"""Summarise frozen per-input costs. Nanoseconds in raw data, milliseconds in reports."""
from collections import Counter,defaultdict
from itertools import permutations
from pathlib import Path
import argparse,csv,json,io,statistics,hashlib
from math import floor

V=Path(__file__).resolve().parent
E=V/'evaluation'
M=('B','C0','C2')
ORDERS=['/'.join(x) for x in permutations(M)]


def require(ok,why):
    if not ok:
        raise ValueError(why)


def read(name):
    with (E/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def p95(ns):
    # Linear interpolation at (n-1)*0.95.
    a=sorted(ns)
    k=(len(a)-1)*.95
    j=floor(k)
    return a[j]+(k-j)*(a[min(j+1,len(a)-1)]-a[j])


def report(level,g,layout,r):
    cnt=Counter(x['order'] for x in r)
    out=dict(level=level,g=g,layout=layout,n=len(r),
             order_min=min(cnt[o] for o in ORDERS),order_max=max(cnt[o] for o in ORDERS))
    t={m:[int(x[m]) for x in r] for m in M}
    for m in M:
        require(min(t[m])>0,m)
        out[m+'_median_ms']=f'{statistics.median(t[m])/1e6:.7f}'
        out[m+'_p95_ms']=f'{p95(t[m])/1e6:.7f}'
    for u,v in [('C0','B'),('C2','B'),('C2','C0')]:
        out[u+'_over_'+v+'_median_pair']=f'{statistics.median(x/y for x,y in zip(t[u],t[v])):.6f}'
    out['C2_minus_C0_median_ms']=f'{statistics.median(x-y for x,y in zip(t["C2"],t["C0"]))/1e6:.7f}'
    out['peak_process_bytes']=max(int(x['peak']) for x in r)
    return out


def summarise():
    receipt=json.loads((E/'receipt.json').read_bytes())
    require(all(hashlib.sha256((E/name).read_bytes()).hexdigest()==h
                for name,h in receipt['resources'].items()),'frozen counters')
    require(receipt['issues']==0 and not receipt['finish']['denied'],'aborts')
    r=read('runtime.csv')
    packets=[json.loads(x) for x in (V.parent/'evaluation/submission.jsonl').read_bytes().splitlines()]
    require(len(r)==len(packets)==620 and len({x['token'] for x in r})==620,'tokens')
    graphs,layouts=defaultdict(list),defaultdict(list)
    for i,(x,p) in enumerate(zip(r,packets)):
        require(x['token']==p['token'] and x['layout']==p['layout'] and x['order']==ORDERS[i%6],'order')
        graphs[x['g'],x['layout']].append(x)
        layouts[x['layout']].append(x)
    require(len(graphs)==70 and [len(layouts[k]) for k in ('z_55','xyz_35','xyz_all')]==[260,260,100],
            'layout size')
    rows=[report('all','*','*',r)]
    rows.extend(report('layout','*',k,x) for k,x in layouts.items())
    rows.extend(report('graph',g,l,x) for (g,l),x in graphs.items())
    require(all(x['order_max']-x['order_min']<=1 for x in rows if x['level']!='layout'),'balance')
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode('utf-8-sig')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    raw=summarise()
    p=V/'timing.csv'
    if args.build:
        with p.open('xb') as f:
            f.write(raw)
    require(p.read_bytes()==raw,'summary drift')
    print('PASS 620 paired kernel timings, 70 graph-layout groups')
