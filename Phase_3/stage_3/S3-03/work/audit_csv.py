"""Read only the S3-03 CSVs. A scalar check independent of numpy and the archive code."""
import csv,math
from pathlib import Path
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent

def rows(n):
    with (D/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def check(ok,where):
    if not ok:
        raise ValueError(where)
def close(a,b,where):
    check(math.isclose(float(a),float(b),abs_tol=1e-20,rel_tol=2.e-11),where)
def p95(v):
    s=sorted(v)
    k,r=divmod((len(s)-1)*95,100)
    return s[k] if not r else s[k]+r*(s[k+1]-s[k])/100
def audit():
    layouts=('z_55','xyz_35')
    qs=('4','2','1','0.5','0.2','0.1','0.05','never')
    cuts={(x['design'],x['q_pct']):x for x in rows('thresholds')}
    n=Counter()
    counts=defaultdict(Counter)
    tails=defaultdict(list)
    samples={(x['design'],int(x['file_row0'])):x for x in rows('examples')}
    checked=0
    for x in rows('actions'):
        l=x['design']
        m=int(x['file_row0'])
        n[l]+=1
        h=m<120000
        t=int(x['true0'])
        z=int(x['g'])
        check(l in layouts and m==59999+n[l] and int(x['error_row0'])==m-60000 and
              (x['kind']=='H')==h==(t==-1) and 25<=z<=54,(l,m))
        d,pt,s,ref,u,f0,f1=[float(x[k]) for k in ('d','point','score','H4_ref','H4_4','n0','n1_4')]
        ids=list(map(int,x['pre0'].split('|'))) if x['pre0'] else []
        A=s>float(cuts[l,'4']['alarm_tau'])
        out=x['pre0'] if A else ''
        check(int(x['alarm'])==A and int(x['eligible'])==(pt>0) and x['issued0']==out,(m,'alarm'))
        first=ids[0] if ids else -1
        if not h:
            check(int(x['pre_hit'])==(t in ids) and int(x['R3'])==(A and t in ids) and
                  int(x['R1'])==(A and pt>0 and first==t),(l,m,'R3'))
        ex=samples.get((l,m))
        if ex:
            checked+=1
            check(ex['issued0']==out and int(ex['true0'])==t,(m,'trace'))
        for q in qs:
            w=A and pt>0 and q!='never' and s>float(cuts[l,q]['update_tau'])
            code=('H' if h else 'C' if first==t else 'W') if w else ('R' if A else 'N')
            check(x['never' if q=='never' else 'q'+q.replace('.','_')]==code,(m,q))
            loss=(pt if h else abs(d-pt) if first==t else d+pt) if w else d
            v=u if w else ref
            f=f1 if w else f0
            if q=='4':close(loss,x['L1_4'],m)
            if ex and q in ('4','0.5','0.05'):
                suffix={'4':'4','0.5':'05','0.05':'005'}[q]
                check(int(ex['out0_'+suffix])==(first if w else -1),m)
                close(ex['H4_um_'+suffix],v,m)
                close(ex['L1_'+suffix],loss,m)
                close(ex['flex_sq_'+suffix],f,m)
            y=counts[l,q,z]
            group='H' if h else 'D'
            y['n'+group]+=1
            y[group+'_alarm']+=A
            y[group+'_defer']+=code=='R'
            y[group+'_write']+=w
            y['H4_'+group]+=v
            y['L1_'+group]+=loss
            y['f_'+group]+=f
            if not h:
                y['H4_ref']+=ref
                y['f0']+=f0
                y['D_R3']+=A and t in ids
                y['D_R1']+=A and first==t and pt>0
                y['D_worse']+=v>ref
                y['D_right']+=code=='C'
                y['D_wrong']+=code=='W'
            tails[l,q,group].append(v)
    check(n==Counter({l:60000*2 for l in layouts}) and checked==len(samples)==10,n)
    risk=list(rows('risk_by_graph'))
    check(len(counts)==len(risk)==480,'graph count')
    for x in risk:
        key=(x['design'],x['q_pct'],int(x['g']))
        y=counts.pop(key)
        for k in 'nH nD H_alarm D_alarm H_defer D_defer H_write D_write D_R3 D_R1 D_right D_wrong D_worse'.split():
            check(y[k]==int(x[k]),(key,k))
        for k in ('H4_H','H4_D','H4_ref','L1_H','L1_D'):
            close(y[k]/y['nH' if k.endswith('_H') else 'nD'],x[k],(key,k))
        close(math.sqrt(y['f_D']/y['f0']),x['flex_D'],key)
        close(math.sqrt(y['f_H']/y['nH']),x['flex_H'],key)
    trade=list(rows('tradeoff'))
    check(len(trade)==32,'summary')
    for x in trade:
        key=x['design'],x['q_pct']
        g=[r for r in risk if (r['design'],r['q_pct'])==key]
        eq=x['weight']=='graph30'
        def avg(k,h=False):
            return math.fsum(float(v[k])*(1/30 if eq else int(v['nH' if h else 'nD'])/60000) for v in g)
        d,h,r=avg('H4_D'),avg('H4_H',True),avg('H4_ref')
        for k,y in [('H4_D',d),('H4_H',h),('H4_ref',r)]:
            close(x[k],y,(key,k))
        for k in ('H','D'):
            p=avg(k+'_H4_p95') if eq else p95(tails[key+(k,)])
            close(x[k+'_H4_p95'],p,(key,k,'p95'))
        if key[1]=='never':
            check(x['p_star']=='' and x['crossing']=='equal_all',key)
        else:
            close(x['p_star'],h/(r-d+h),key)
        for p in (.1,1,5,10):
            close(x[f'R_{p:g}pct'],(p*d+(100-p)*h)/100,key)
    for x in rows('tails'):
        if x['group'] in ('H','D'):
            values=tails[x['design'],x['q_pct'],x['group']]
            check(len(values)==int(x['n']),x['group'])
            close(p95(values),x['H4_p95'],x['group'])
            close(max(values),x['H4_max'],x['group'])
    print('PASS scalar CSV replay, 240000 rows, eight policies, 480 graphs x policies, 32 summary rows, 10 examples')
if __name__=='__main__':
    audit()
