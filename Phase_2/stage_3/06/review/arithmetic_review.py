"""Audit arithmetic E bounds using archived projections and scores. No predictions or solves."""
import csv, hashlib, io, math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, median

HERE=Path(__file__).resolve().parent
R=HERE.parent
TOL=1e-9
SEEDS=('11','29','47')
GROUPS={'ID_inner':(18,4),'large_inner':(12,4),'dev_template':(18,30),'train_template':(9,30)}
METHODS={'recovered':'recovery_checks.csv','hard':'physics_pairs.csv',
         'potential':'energy_062/evaluation/physics_pairs.csv','balance':'balance_062/evaluation/physics_pairs.csv'}
SOLVERS=['J_sq10','J_sq12','J_sq14','J_alt_sq10','J_alt_sq12','J_alt_sq14','J_bal_sq12','J_gelsy_sq']
def read(p):
    with (R/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index(p,keys):
    rows=read(p)
    by={tuple(r[k] for k in keys):r for r in rows}
    assert len(by)==len(rows),(p,'duplicate')
    return by
def save(f,rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    raw=s.getvalue().encode('utf-8-sig');p=HERE/f
    if p.exists():assert p.read_bytes()==raw,p
    else:
        with p.open('xb') as h:h.write(raw)
def p95(a):
    order=sorted(a);q=(len(order)-1)*.95
    j=int(q)
    return order[j]+(q-j)*(order[math.ceil(q)]-order[j])
def agg(rows,k):
    # All templates are one class. Inner S and W have two keys each.
    cls=defaultdict(list)
    for r in rows:cls[r['key'][0]].append(r[k])
    return fmean(fmean(v) for v in cls.values())
def main():
    assert __debug__
    pins={}
    for mf in ['manifest_A.csv','manifest_B.csv','manifest_062.csv','manifest_balance_062.csv']:
        pins.update({row['path']:row['sha256'] for row in read(mf)})
    for path in ['representation.csv','independent.csv',*METHODS.values()]:
        assert hashlib.sha256((R/path).read_bytes()).hexdigest()==pins[path],path
    k2=['tag','key'];k3=k2+['seed']
    fits=index('representation.csv',k2)
    cross=index('independent.csv',k2)
    actual={m:index(p,k3) for m,p in METHODS.items()}
    assert len(fits)==930 and fits.keys()==cross.keys()
    expected={(*k,s) for k in fits for s in SEEDS}
    dev={k for k in expected if fits[k[:2]]['group']!='train_template'}
    assert len(dev)==1980
    for m,rows in actual.items():assert set(rows)==(expected if m=='recovered' else dev)
    detail=[];measured=defaultdict(list)
    for pair,a in fits.items():
        g=a['group'];c=cross[pair]
        assert c['group']==g and g in GROUPS and a['valid']==a['J_reliable']==a['J_over2']=='1'
        assert a['J_near']==a['J_rank_changed']=='0'
        joint={**a,**c}
        ranks=[int(joint[k.replace('sq','rank')]) for k in SOLVERS]
        values=[float(joint[k]) for k in SOLVERS]
        assert set(ranks)=={70} and int(a['J_cols'])==70 and all(map(math.isfinite,values))
        low=min(values);span=max(values)-low
        assert span<=TOL and low>TOL+.02**2
        floor=math.sqrt(max(0.,low-TOL)/3)
        row={k:a[k] for k in ('group','parent','family','scale','tag','key')}
        row.update(rank=min(ranks),n_estimates=len(values),J_min=low,J_spread=span,tol=TOL,
                   E_bound=floor,E_bound_above_2pct=int(floor>.02),excludes_joint_2pct=int(low-TOL>.02**2))
        for s in SEEDS:
            key=(*pair,s)
            for m,rows in actual.items():
                if key not in rows:continue
                v=rows[key]
                assert v['parent']==a['parent'] and v['group']==g and v['step']=='20000'
                assert v['common']==v['valid_'+m]=='1' and v['new_fail']=='0'
                if m=='recovered':
                    assert v['valid_direct']=='1'
                    assert all(v['direct_'+q+'_near']=='0' for q in 'uNR')
                    e=float(v['direct_E'])
                    assert abs(e-fmean(float(v['direct_'+q]) for q in 'uNR'))<1e-12
                    row['direct_'+s]=e
                else:
                    assert (v['index0'],v['distribution'],v['slots'],v['state'])==('199','S','H+','H')
                    assert v['force_sha']==actual['hard'][key]['force_sha']
                vals=[float(v[m+'_'+q]) for q in 'uNR']
                E=float(v[m+'_E']); MS=float(v[m+'_MS'])
                assert min(vals)>=0 and abs(fmean(vals)-E)<1e-12
                assert math.isclose(fmean(t*t for t in vals),MS,rel_tol=1e-12,abs_tol=1e-12)
                assert 3*E*E>=MS-1e-12 and MS>=low-TOL and E>=floor-1e-12
                measured[m,g].append((E-floor,MS-low,key))
        detail.append(row)
    parents=[];summary=[]
    for g,(n,nloads) in GROUPS.items():
        rows=[v for v in detail if v['group']==g]
        assert len(rows)==n*nloads
        grouped=defaultdict(list)
        for v in rows:grouped[v['parent']].append(v)
        assert len(grouped)==n
        items=[]
        for parent,rr in sorted(grouped.items()):
            assert len(rr)==nloads and len({v['tag'] for v in rr})==1
            assert {v['key'] for v in rr}==({'S350','S650','W200','W400'} if nloads==4 else {f'C{i:02}' for i in range(1,31)})
            it=dict(group=g,parent=parent,tag=rr[0]['tag'],loads=nloads,E_bound=agg(rr,'E_bound'))
            it.update({'direct_'+s:agg(rr,'direct_'+s) for s in SEEDS})
            parents.append(it);items.append(it)
        bound=fmean(r['E_bound'] for r in items)
        tail=p95(r['E_bound'] for r in items)
        for s in (*SEEDS,'mean'):
            use=SEEDS if s=='mean' else (s,)
            ref=fmean(fmean(r['direct_'+j] for r in items) for j in use)
            ref_tail=fmean(p95(r['direct_'+j] for r in items) for j in use)
            summary.append(dict(group=g,seed=s,parents=n,graph_loads=len(rows),direct_E=ref,E_bound=bound,
                   E_bound_above_2pct=sum(v['E_bound_above_2pct'] for v in rows),
                   excludes_joint_2pct=sum(v['excludes_joint_2pct'] for v in rows),
                   direct_parent95=ref_tail,E_bound_parent95=tail,
                   ID_gain_ceiling=1-bound/ref if g=='ID_inner' and s!='mean' else '',
                   template_limit=1.05*ref if g=='dev_template' and s=='mean' else '',
                   ID_tail_limit=1.05*ref_tail if g=='ID_inner' and s=='mean' else ''))
    assert len(parents)==57
    limits=[r['ID_gain_ceiling'] for r in summary if r['ID_gain_ceiling']!='']
    tmpl,=[r for r in summary if r['template_limit']!='']
    main,=[r for r in summary if r['ID_tail_limit']!='']
    tests=[
        dict(rule='median_ID_gain',bound_type='upper',estimate=median(limits),required='>=',threshold=.05),
        dict(rule='improved_seeds',bound_type='upper',estimate=sum(v>0 for v in limits),required='>=',threshold=2),
        dict(rule='template_E',bound_type='lower',estimate=tmpl['E_bound'],required='<=',threshold=tmpl['template_limit']),
        dict(rule='ID_parent_P95',bound_type='lower',estimate=main['E_bound_parent95'],required='<=',threshold=main['ID_tail_limit'])]
    for test in tests:
        test['incompatible']=int(test['estimate']<test['threshold'] if test['required']=='>=' else test['estimate']>test['threshold'])
    checked=[]
    for (m,g),v in measured.items():
        smallest=min(v)
        checked.append(dict(method=m,group=g,keys=len(v),min_E_minus_bound=smallest[0],min_MS_minus_Jmin=min(r[1] for r in v),
                            tag=smallest[2][0],key=smallest[2][1],seed=smallest[2][2],violations=sum(x[0]<-1e-12 for x in v)))
    save('arithmetic_by_load.csv',detail)
    save('arithmetic_by_parent.csv',parents)
    save('arithmetic_groups.csv',summary)
    save('arithmetic_D.csv',tests)
    save('arithmetic_checks.csv',checked)
    print(len(detail),'loads; largest J spread',max(v['J_spread'] for v in detail))
    for r in summary:
        if r['seed']=='mean':print(r['group'],r['direct_E'],r['E_bound'],r['E_bound_above_2pct'])
    print(tests)
if __name__=='__main__':main()

