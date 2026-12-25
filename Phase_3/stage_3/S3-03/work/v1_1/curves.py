"""S3-03 v1.1 | Paired historical curves from four frozen summary tables.
build() returns CSV/CSV/SVG bytes only. No case data, calibration, or inference.
"""
import csv
import hashlib
import io
import math
from pathlib import Path
from xml.etree import ElementTree
import numpy as np

BASE = Path(__file__).resolve().parent.parent
PINS = {
    'risk_by_graph.csv': 'ed6a0a41e580016680675d26c3a0fb9417caf640bc412f4f69a254c241a74c3b',
    'tradeoff.csv': '7ade5537391d0ad5c2c12689cc8ab4b8f7974ef495a27d866d3b58c232103f46',
    'by_scope.csv': '48e9cd700b721039b50a26492096175277805bbb8f15425790bd3932a0718ade',
    'uncertainty.csv': '89ace08b97bb6012abb7c8708fdcf540eb077ac3143d3fda76f1f4cecf32008b',
}
SEED, BRANCH, REPS = 326120307, 31, 10000
SCOPES = {'graph30': '总体 · 30 图', 'C1': '柱面 C1 · 10 图',
          'C2': '球面 C2 · 10 图', 'F1': '平板 F1 · 10 图'}
LAYOUTS = {'z_55':'Z 55%', 'xyz_35':'同站 XYZ 35%'}
LINES = {'4':'#275ba5', '0.5':'#00796d', '0.05':'#bd4d14'}
# A 1/40-decade grid. Replace exact decades explicitly to retain the original scenarios.
P = np.logspace(-4., -1., 121)
P[::40] = (.0001, .001, .01, .1)
P = np.sort(np.append(P, .05))

def require(ok, msg):
    if not ok:
        raise ValueError('curves: '+msg)

def read(name):
    raw = (BASE/name).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PINS[name], 'pin '+name)
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))

def emit(rows):
    out = io.StringIO(newline='')
    wr = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    return out.getvalue().encode('utf-8-sig')

def take():
    idx = np.empty((REPS+1,30),dtype=np.int64)
    idx[0] = np.arange(30)
    # Match v1.0. A shared paired draw across both layouts and all policies.
    offsets = np.repeat([0,10,20],10)
    for b in range(REPS):
        ss = np.random.SeedSequence(SEED,spawn_key=(BRANCH,b,1,0,0))
        idx[b+1] = np.random.Generator(np.random.PCG64(ss)).integers(0,10,30) + offsets
    return idx

def close(x,y):
    require(abs(float(x)-float(y))<=1.e-12, f'{x} vs {y}')

def derive():
    graph = {(r['design'],r['q_pct'],int(r['g'])):r for r in read('risk_by_graph.csv')}
    summary = {(r['design'],r['q_pct'],r['weight']):r for r in read('tradeoff.csv')}
    summary.update({(r['design'],r['q_pct'],r['scope']):r for r in read('by_scope.csv')})
    old = {(r['design'],r['q_pct']):r for r in read('uncertainty.csv') if r['metric']=='pstar_vs_never'}
    require(len(graph)==480 and len(summary)==112 and len(old)==14, 'table grid')
    ix = take()
    cross,curve = [],[]
    for design in LAYOUTS:
        base = [graph[design,'4',g] for g in range(25,55)]
        family = np.array([r['family'] for r in base])
        require(list(family)==['C1']*10+['C2']*10+['F1']*10,'strata')
        for q in LINES:
            rows = [graph[design,q,g] for g in range(25,55)]
            for a,b in zip(base,rows):
                require(all(a[k]==b[k] for k in ('nH','nD','family','H_alarm','D_R1','D_R3','H4_ref')),
                        'pairing, alarm, list or reference changed')
                require(0<=int(b['H_write'])<=int(b['H_alarm'])<=int(b['nH']),'health accounting')
                for k in ('H_alarm','H_write'):
                    close(int(b[k])/int(b['nH']),b[k+'_rate'])
            for scope in SCOPES:
                sub = ix if scope=='graph30' else ix[:,family==scope]
                s = summary[design,q,scope]
                def avg(field):
                    return np.array([float(r[field]) for r in rows])[sub].mean(axis=1)
                ref,dam,health = map(avg, ('H4_ref','H4_D','H4_H'))
                for k,x in zip(('H4_ref','H4_D','H4_H'),(ref,dam,health)):
                    require(np.isfinite(x).all() and min(x)>=0, k)
                    close(x[0],s[k])
                gain = ref-dam
                valid = gain>0
                star = np.divide(health, gain+health, out=np.full_like(health,np.nan), where=valid)
                if valid[0]:
                    close(star[0],s['p_star'])
                lo,hi = np.quantile(star[1:],[.025,.975]) if valid.all() else (None,None)
                if scope=='graph30':
                    row = old[design,q]
                    require(valid.all() and int(row['valid'])==int(row['reps'])==REPS,'mother replicates')
                    for k,x in zip(('estimate','lo95','hi95'),(star[0],lo,hi)):
                        close(x,row[k])
                meta = dict(scope=scope,design=design,q_pct=q,graphs=sub.shape[1],reps=REPS,
                            seed=SEED,branch=BRANCH)
                cross.append(dict(**meta,nH=s['nH'],nD=s['nD'],H_alarm=s['H_alarm'],H_write=s['H_write'],
                    H_alarm_graph_rate=s['H_alarm_rate'],H_write_graph_rate=s['H_write_rate'],
                    H4_ref=ref[0],H4_D=dam[0],H4_H=health[0],p_star=star[0] if valid[0] else None,
                    lo95=lo,hi95=hi,valid=int(valid[1:].sum()),zero_boundary=int((star[1:]==0).sum()),
                    status='historical_only' if valid.all() else 'undefined_replicate_or_point'))
                # Difference to never, formed within each replicate. No subtraction of marginal quantiles.
                diff = health[:,None]*(1.-P) - gain[:,None]*P
                require(np.isfinite(diff).all(), 'risk replicates')
                low,high = np.quantile(diff[1:],[.025,.975],axis=0)
                for p,y,l,h in zip(P,diff[0],low,high):
                    if p in (.001,.01,.05,.1):
                        close(y,s[f'R_{p*100:g}pct_minus_never'])
                    curve.append(dict(**meta,p=p,delta_um=y,lo95_um=l,hi95_um=h,valid=REPS))
    require(len(cross)==24 and len(curve)==24*len(P),'output grid')
    return cross,curve


def draw(cross,curve):
    """Static SVG. Consistent signed asinh scale shows crossings close to zero."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1760" height="1240" viewBox="0 0 1760 1240" role="img" aria-labelledby="title desc">',
           '<title id="title">历史 H4 混合误差与从不更新的差值</title>',
           '<desc id="desc">四块按总体及三族分面，每块左为 Z55，右为 XYZ35。三条线表示更新策略相对从不更新的图均误差变化，零以下为误差减少。面积表示各点独立的分位带。</desc>',
           '<style>text{font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>',
           '<rect width="1760" height="1240" fill="#f2f5f8"/>']
    def text(x,y,t,sz=18,color='#233853',weight=400,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{sz}" font-weight="{weight}" text-anchor="{anchor}">{t}</text>')
    def line(x1,y1,x2,y2,color='#d7e0e8',w=1,dash='none'):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
    dash = {'4':'none','0.5':'10 3','0.05':'3 3'}
    text(46,55,'损伤占比如何改变更新的预测代价',36,'#152b45',700)
    text(48,95,'历史 H4  ·  图等权混合误差减去从不更新的误差（μm）  ·  零线以下表示误差减少',21)
    text(1710,52,'S3-03    /    1.1    /    开发样本',19,'#53677c',500,'end')
    text(1090,96,'更新尾部',18)
    for i,(q,color) in enumerate(LINES.items()):
        x=1195+165*i
        line(x,89,x+52,89,color,4,dash[q])
        text(x+65,96,q+'%',20,color,700)
    for k,(scope,label) in enumerate(SCOPES.items()):
        l = 40+852*(k%2)
        t = 127+493*(k//2)
        svg.append(f'<rect x="{l}" y="{t}" width="828" height="470" fill="white" rx="14" stroke="#d8e1ea"/>')
        text(l+24,t+37,label,24,'#152b45',700)
        text(l+800,t+36,'损伤占比 p（对数轴）',17,'#546b82',400,'end')
        low,high = math.asinh(-.2/.0005),math.asinh(.05/.0005)
        def Y(v):
            require(-.2<=v<=.05,'ordinate outside plot')
            return t+88+286*(high-math.asinh(v/.0005))/(high-low)
        for j,(design,heading) in enumerate(LAYOUTS.items()):
            left = l+88+375*j
            def X(p):
                return left+330*(math.log10(p)+4)/3
            text(left+165,t+71,heading,19,'#233853',600,'middle')
            for v in (.05,.01,.002,0.,-.002,-.01,-.05,-.2):
                line(left,Y(v),left+330,Y(v),'#dbe3ec')
                if j==0:
                    text(left-12,Y(v)+5,format(v,'g').replace('-','−'),16,'#51657c',400,'end')
            for p in (.0001,.001,.01,.1):
                line(X(p),t+88,X(p),t+374)
                text(X(p),t+397,f'{p*100:g}%',16,'#51657c',400,'middle')
            series = {}
            for q,color in LINES.items():
                key = (scope,design,q)
                def belongs(r):
                    return (r['scope'],r['design'],r['q_pct'])==key
                pts = [r for r in curve if belongs(r)]
                s = next(r for r in cross if belongs(r))
                require(len(pts)==len(P), 'curve length')
                def coords(field):
                    return [f"{X(r['p']):.3f},{Y(r[field]):.3f}" for r in pts]
                band = ' '.join(coords('hi95_um')+coords('lo95_um')[::-1])
                svg.append(f'<polygon points="{band}" fill="{color}" fill-opacity="0.15"/>')
                series[q] = (' '.join(coords('delta_um')),s['p_star'])
            line(left,Y(0),left+330,Y(0),'#364e67',1.65)
            text(left-6,t+436,'p*',18,'#233853',600)
            for i,(q,color) in enumerate(LINES.items()):
                path,ps = series[q]
                svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.7" stroke-linejoin="round" stroke-dasharray="{dash[q]}"/>')
                if ps is not None and P[0]<=ps<=P[-1]:
                    svg.append(f'<circle cx="{X(ps):.3f}" cy="{Y(0):.3f}" r="4.2" fill="{color}" stroke="white" stroke-width="1.4"/>')
                value = (f'{100*ps:.4f}%' if ps<.001 else f'{100*ps:.3f}%') if ps is not None else '—'
                text(left+70+103*i,t+436,value,17,color,600,'middle')
    text(47,1145,'每个面板采用相同的非线性纵轴（反双曲正弦），近零差值放大。圆点为曲线与零线的交点 p*，平板 0.05% 档的交点在横轴左界外。',18)
    text(47,1181,'阴影为固定阈值、按族配对重抽母图 10,000 次的逐点 95% 分位区间。原七档及四个损伤占比情景保留。',18)
    text(47,1215,'仅作历史敏感性分析。三种策略共用原 4% 报警和名单。图中没有重新定阈或选择最优档位。',18,'#53677c')
    svg.append('</svg>')
    blob = ('\n'.join(svg)+'\n').encode()
    ElementTree.fromstring(blob)
    require(blob.count(b'<polygon ')==24 and blob.count(b'<polyline ')==24, 'series')
    return blob

def build():
    cross,curve = derive()
    return {'crossings.csv':emit(cross),'risk_curve.csv':emit(curve),'curves.svg':draw(cross,curve)}
