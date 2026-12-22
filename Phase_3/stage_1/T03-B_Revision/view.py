"""Rebuild the local, self-contained interactive report from frozen tables."""
from driver import *
from collections import defaultdict
import numpy as np
def name(q):return q['method'] if q['seed']=='0' else q['method']+'_'+q['seed']
def num(a):return None if a=='' else float(a)
def value(q,fields):return [num(q[k]) for k in fields.split()]
def render(verify):
    validate(obj('checks/contrast.json')['outputs'])
    validate(obj('risk/receipt.json')['outputs']);validate(obj('census/receipt.json')['outputs'])
    validate(obj('sensitivity/repeat.json')['outputs'])
    validate({'evaluation/'+k+'.csv':v for k,v in obj('evaluation/receipt.json')['outputs'].items()})
    tables=[]
    def source(s):
        p=s+'.csv'
        tables.append(p)
        return list(read(p))
    data=defaultdict(dict);paired=defaultdict(list);levels=defaultdict(dict);stats=defaultdict(list);cal=defaultdict(list);pairs=defaultdict(list)
    def insert(key,m,values):
        assert m not in data[key] and len(values)==11
        data[key][m]=values
    for q in source('results'):
        n=q['noise'];sc=q['scope'];m=name(q)
        if q['pool']!='dev': continue
        if sc=='pair' and (m.startswith('J') or m=='PairP_11'):
            pairs[n].append([m]+value(q,'true_pair_tried alarm top_hit pair_hit pair_issued false_alarm median_ms failed'))
        if sc not in ('strong','primary') or m.startswith('J') or m.startswith('Pair'):continue
        insert('original'+n+sc,m,value(q,'top_rate false_rate alarm_rate first_rate top_hit n false_alarm healthy_n median_ms mae_hit raw_top')[:-1]+[float(q['raw_top'])/int(q['n'])])
    sr=source('sensitivity/noise')
    health={(q['noise'],q['method']):float(q['mean_alarm']) for q in sr if q['scope']=='healthy'}
    for q in sr:
        n=q['noise'];sc=q['scope'];m=q['method']
        if sc=='healthy':continue
        h=health[n,m]
        insert('repeat'+n+sc,m,[num(q['mean_top']),h,num(q['mean_alarm']),None,num(q['mean_count']),360,h*360,360,None,None,num(q['mean_raw'])])
    risk={(q['exposure'],q['noise'],q['method']):q for q in source('risk/summary')}
    for q in source('census/summary'):
        e=q['exposure'];n=q['noise'];m=q['method']
        if e not in ('other','all'):continue
        v=risk[e,n,m];a=num(v['fp_frozen'])
        insert(e+n+'primary',m,[num(q['top_rate']),a,num(q['alarm']),num(q['first_rate']),int(q['top_count']),int(q['n']),
                      int(v['false']),23040,None,num(q['mae_hit']),num(q['raw'])])
        stats[e+n].append([m,num(v['partial_joint'])])
    def diff(key,a,b,q,fields):
        wanted=[('R3','M3'),('M3','A0'),('M3','P10'),('R10','P10'),('B','A0'),('C10','B'),('Role3','M3')]
        if (a,b) in wanted:paired[key].append([a,b]+value(q,fields))
    for q in source('evaluation/paired'):
        if q['metric']=='top_hit' and q['seed'] in ('0','mean') and q['scope'] in ('primary','strong'):
            diff('original'+q['noise']+q['scope'],q['a'],q['b'],q,'estimate lo hi')
    for q in source('sensitivity/noise_paired'):
        if q['metric']=='effective_top' and q['a'] in ('R3_mean','M3'):
            diff('repeat'+q['noise']+q['scope'],q['a'].split('_')[0],q['b'],q,'mean_pp lo hi')
    for q in source('census/paired'):
        if q['metric']=='top_avg' and q['exposure']!='other_design_out' and q['a'] in ('R3_mean','M3','Role3'):
            diff(q['exposure']+q['noise']+'primary',q['a'].split('_')[0],q['b'],q,'mean lo hi')
    for q in source('checks/scale'):
        k=q['noise']+q['method']
        levels[k][q['scale']]=value(q,'fp_rate_repeat all_alarm all_top all_first')
    for q in source('evaluation/reliability'):
        if int(q['n']):cal[q['noise']+q['scope']+q['method']].append(value(q,'pred observed n'))
    hpd={}
    for q in source('posterior/by_rate'):
        if q['method']=='A0' and q['interval'] in ('HPD_U','ET_U'):
            hpd[q['noise']+str(round(100*float(q['d'])))+q['interval']]=value(q,'correct covered n mean_width_hit')
    for n in ('main','fixed'):
        for row in pairs[n]:
            primary=next(q for q in read('results.csv') if q['pool']=='dev' and q['noise']==n and q['scope']=='primary' and name(q)==row[0])
            row.append(int(primary['pair_issued']))
    assert len(data)==12 and len(levels)==18 and len(hpd)==16
    assert data['originalmainprimary']['M3'][4]==9 and data['originalmainprimary']['R3_11'][4]==11
    assert all(abs(sum(k[-1] for k in q)-720)<1.e-9 for q in cal.values())
    assert all(len(data[k])>=7 and len(paired[k])>0 for k in data)
    assert all(len(v)==19 for v in pairs.values())
    payload=dict(data=data,paired=paired,scale=levels,risk=stats,cal=cal,hpd=hpd,joint=pairs)
    text=Path('view.html.in').read_text(encoding='utf-8')
    js=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    assert text.count('__DATA__')==1
    html=text.replace('__DATA__',js).encode()
    rec=dict(files=code('view.html.in report.py view.py display.py '+' '.join(tables)),views=len(data),rows=sum(map(len,data.values())),
         paired_rows=sum(map(len,paired.values())),calibration=len(cal),joint=sum(map(len,pairs.values())),sha256=hashlib.sha256(html).hexdigest())
    if verify:
        assert rec==obj('checks/report.json') and Path('report.html').read_bytes()==html
    else:
        put('report.html',html);dump('checks/report.json',rec)
    return {k:v for k,v in rec.items() if k!='files'}
