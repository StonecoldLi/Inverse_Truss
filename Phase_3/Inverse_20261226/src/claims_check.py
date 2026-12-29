"""Independent numerical cross-checks from ordinary released CSVs. No NPZ or historic sources.
python src/claims_check.py [--out new_file.json]
"""
from pathlib import Path
import re, math,io,zipfile,json,csv,argparse
from collections import Counter
from xml.etree import ElementTree
from scipy.stats import beta
D=Path(__file__).resolve().parents[1]
def rows(path):
    with (D/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def one(path,**selectors):
    v,=[a for a in rows(path) if all(a[k]==str(b) for k,b in selectors.items())]
    return v
def cp(k,n,tail):
    return [float(beta.ppf(tail,k,n-k+1)) if k>0 else 0.,float(beta.ppf(1.-tail,k+1,n-k)) if k<n else 1.]
def near(a,b,eps=1.e-11):
    assert abs(float(a)-float(b))<eps,(a,b)
def num(q,*s):return [int(q[k]) for k in s]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    arg=ap.parse_args()
    ix=rows('handoff/index.csv')
    out=dict(models=len(ix),members=sum(int(q['members']) for q in ix))
    assert (out['models'],out['members'])==(40,54790)
    assert len(rows('tables/experiments.csv'))==28 and sum(int(v['model_cases']) for v in rows('tables/experiments.csv'))==23490000
    # Each denominator includes all damaged cases; intervals are computed from integer counts.
    for k,h in [('R',41337),('P_opt',43156),('J',42451)]:
        x=one('runs/confirm/summary.csv',config=k)
        assert num(x,'nd','hits3')==[60000,h]
        near(x['R3'],h/60000)
        out['equal_cost_'+k]=h/60000
    raw=one('runs/raw_frames/summary.csv',config='equal')
    assert num(raw,'fa','hits3','nh','nd')==[2384,49269,60000,60000]
    x=one('runs/competition/summary.csv')
    h=cp(int(x['hit_upper']),int(x['nd']),.025)[1];f=cp(int(x['fa_lower']),int(x['nh']),.025)[0]
    out['full_xyz_upper']=h+float(x['gamma'])*(.05-f)+1.e-8
    near(out['full_xyz_upper'],x['competition_upper'])
    assert .79555<out['full_xyz_upper']<.79565
    ix=rows('handoff/individual_designs.csv')
    assert ix==rows('tables/individual.csv')
    keys={(v['g'],v['arm']):v for v in ix}
    assert len(keys)==len(ix)==120
    main=rows('runs/individual/by_graph.csv')
    for v in main:
        z=keys[v['g'],v['arm']]
        assert all(z[k]==v[k] for k in z if k in v)
        n,h,k,f=num(v,'nd','nh','hits3','fa')
        assert n==h==30000
        for prefix,t in [('a',f),('',k)]:
            a,b=cp(t,n,.05/480)
            near(v[prefix+'lo'],a);near(v[prefix+'hi'],b)
        assert int(v['joint'])==int(float(v['ahi'])<=.05 and float(v['lo'])>=.8)
        assert int(v['stations'])==sum(num(v,'X','Y','Z')) and int(v['raw'])==int(v['stations'])*4*int(v['r'])
        assert int(v['hits1'])+int(v['wrong'])+int(v['defer'])==n
    cfg={}
    for a in 'VSC':
        t=[v for v in main if v['arm']==a]
        cfg[a]={k:sum(int(v[k]) for v in t) for k in ['nh','fa','nd','hits3','joint','raw','correct_strict','wrong_strict','health_strict']}
        agg=one('runs/individual/summary.csv',family='all',arm=a)
        assert all(int(agg[k])==v for k,v in cfg[a].items())
    assert [q['joint'] for q in cfg.values()]==[25,29,40]
    assert cfg['C']['fa']==47941 and cfg['C']['hits3']==1026040
    cs=[v for v in ix if v['arm']=='C']
    near(min(float(v['lo']) for v in cs),.8307347553660995)
    near(max(float(v['ahi']) for v in cs),.04778595687629494)
    assert {v['g'] for v in cs if v['family']=='cyl' and float(v['upper_30'])>=.8}=={'31'}
    r=Counter()
    for v in cs:
        a=int(v['raw']);b=int(keys[v['g'],'V']['raw'])
        assert b==int(keys[v['g'],'S']['raw'])
        r['less' if a<b else 'more' if a>b else 'same']+=1
    assert r=={'less':24,'same':3,'more':13}
    out.update(configurations=cfg,cost_change=r,reduction=1.-cfg['C']['raw']/cfg['V']['raw'])
    # Check newly introduced conservative update and its exact-binomial bound.
    new=[]
    for m in ['broad','strict','p01','p001']:
        a=one('runs/cautious/totals.csv',method=m)
        v=one('runs/cautious/precision.csv',method=m,prevalence=.01)
        n,h,c,e,f,keep=num(a,'nd','nh','true_write','wrong','false_write','no_write')
        assert n==h==1200000 and c+e+keep==n
        for k in ('false_write','true_write','wrong','no_write','bias_write'):
            assert sum(int(z[k]) for z in rows('runs/cautious/by_graph.csv') if z['method']==m)==int(a[k])
        lo,hi=cp(c,n,.05/24);u,w=cp(e,n,.05/24);x,y=cp(f,h,.05/24)
        near(v['ppv'],c/(c+e+99*f));near(v['lo'],lo/(lo+w+99*y));near(v['hi'],hi/(hi+u+99*x))
        q=one('runs/cautious/risk.csv',method=m,load='0',prevalence=.01)
        take=[t for t in rows('runs/cautious/loads.csv') if t['method']==m]
        for field in ['z_um','force_N']:
            val=math.fsum(float(z[field])*int(z['n'])*(.99 if z['state']=='health' else .01) for z in take)/(n*3)
            near(q[field],val)
        new.append(dict(method=m,correct=c,wrong=e,false=f,ppv=float(v['ppv']),z_um=float(q['z_um']),force_N=float(q['force_N'])))
    assert new[1]['correct']-new[2]['correct']==163245 and new[2]['wrong']==686
    assert new[2]['force_N']<new[1]['force_N'] and new[2]['z_um']>new[1]['z_um']
    out['write_1pct']=new
    out['confirmation_620_intervals']={k:cp(t,1200000,.0125) for k,t in [('alpha',47926),('R3',1026055)]}
    out['eight_rates_halfwidth']=math.sqrt(math.log(320)/400000)
    by=rows('runs/load_veto/by_graph.csv')
    for v in rows('runs/load_veto/summary.csv'):
        if v['family']!='all':continue
        t=[q for q in by if q['scenario']==v['scenario'] and q['method']==v['method']]
        assert len(t)==40
        for k in ['nh','nd','fa','hits3','false_write','correct','wrong','no_write']:
            assert sum(int(q[k]) for q in t)==int(v[k])
    assert num(one('runs/load_veto/summary.csv',family='all',scenario='high',method='p01_Q'),'fa','hits3','false_write','correct','wrong')==[192787,61879,583,9742,706]
    assert num(one('runs/bow/summary.csv',group='B+BM'),'n','pre','new','Zhit','Fhit','good_original')==[672,206,252,152,202,109]
    assert sum(int(q['effective'] or '0') for q in rows('handoff/ansys_check.csv') if int(q['member']))==5
    for k,z in [('B',.8238),('closed',.8227),('coupled_D',.7891),('coupled_J',.7879)]:
        near(one('tables/learning.csv',model=k)['R3'],z,.00005)
    doccheck={}
    for pattern,extra in [('第4章*.docx',['672','1.25','46','385']),('空间网架*报告.docx',['19 712','19 579','85.50%','20.10%'])]:
        p,=[f for f in D.glob(pattern) if not f.name.startswith('~$')]
        with zipfile.ZipFile(p) as z:root=ElementTree.fromstring(z.read('word/document.xml'))
        full=''.join(''.join(root.itertext()).split())
        markers=['1 026 040','47 941','55 580','44 408','79.56%','71.93%','163 245','79 484','772 596','99.91','134 672','192 787','14.47','15.43','83.07','4.78']+extra
        for s in markers:assert ''.join(s.split()) in full,(p.name,s)
        doccheck[p.name]=len(markers)
    out.update(text_markers=doccheck)
    if arg.out:
        with arg.out.open('x',encoding='utf8') as fp:json.dump(out,fp,ensure_ascii=False,indent=2)
    print('PASS: counts, full denominators, simultaneous intervals, competition, priors, new loads, cases, both documents')
if __name__=='__main__':main()

