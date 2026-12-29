"""Reorganise the independent fixed-coefficient audit without discarding indeterminate results."""
from pathlib import Path
import json,csv,argparse,statistics as st
P=Path(__file__).resolve().parents[1];R=P/'results'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def save(out,path,rows):
    out.mkdir(parents=True,exist_ok=True)
    with (out/path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summary(out,folder=None,partial=False):
    b=folder or R/'arithmetic'
    models=[r['g'] for r in read(P/'inputs/bridge/index.csv')]
    if partial:models=[g for g in models if (b/'models'/(g+'.json')).is_file()]
    head=[json.loads((b/'models'/(g+'.json')).read_text(encoding='utf-8')) for g in models]
    data=[r for g in models for r in read(b/'models'/(g+'.csv'))]
    if not partial:assert len(data)==12750 and len(head)==40
    values=[]
    def strongest(xs):
        if '' in xs:return ''
        return max(map(float,xs))
    def verdict(z,cols,model,cut):
        grades=[int(z[q+'_'+model+'_'+cut]) for q in cols]
        return min(grades)
    for name in ('update','refined','graph4'):
        for col in ('u','N','R','uNR'):
            use=[z for z in data if all(int(z[q+'_active']) for q in col)]
            weak=[z for z in data if not all(int(z[q+'_active']) for q in col)]
            rr=dict(method=name,channels=col,n=len(data),active=len(use),weak=len(weak))
            for key in ['pct2','tight']:
                mark=[verdict(r,col,name,key) for r in use]
                rr[key+'_yes']=mark.count(1);rr[key+'_no']=mark.count(-1);rr[key+'_open']=mark.count(0)
            rr.update(largest_upper=strongest([z[q+'_'+name+'_max'] for z in use for q in col]),
                      largest_abs_upper=strongest([z[col+'_'+name+'_abs_max'] for z in data]) if len(col)==1 else '',
                      largest_weak_abs_upper=strongest([z[col+'_'+name+'_abs_max'] for z in weak]) if len(col)==1 and weak else '')
            values.append(rr)
    save(out,'arithmetic.csv',values)
    def mx(k):return max(v[k] for v in head)
    checks=[]
    for q in 'uNR':
        v=dict(ch=q,pairs=len(data),models=len(head),max_defect=mx('inverse_defect_inf'),max_baseline=mx('max_baseline_r_N'),
               max_current=max(float(z['rD_N']) for z in data),max_radius=max(float(z[q+'_radius']) for z in data),
               D_changed=sum(1-int(z[q+'_d_match']) for z in data),G_changed=sum(1-int(z[q+'_g_match']) for z in data),
               group_mismatch=sum(z[q+'_active']!=z[q+'_active_G'] for z in data),
               earlier_upper_pass=sum(z[q+'_G_bound']=='1' for z in data),
               earlier_upper_fail=sum(z[q+'_G_bound']=='-1' for z in data),
               earlier_upper_open=sum(z[q+'_G_bound']=='0' for z in data))
        checks.append(v)
    save(out,'arithmetic_audit.csv',checks)
    durations=[]
    for group in ('grids','trusses'):
        hs=[h for h in head if (h['family']!='TR')==(group=='grids')]
        for key in ('prepare_s','checked_s','overall_s'):
            if not hs:continue
            u=[h[key] for h in hs]
            durations.append(dict(group=group,n=len(u),part=key,smallest=min(u),largest=max(u),median=st.median(u)))
    save(out,'arithmetic_duration.csv',durations)
    sid=[]
    for key in ('small','mix','fallback'):
        p=R/('bound_'+key)/'summary.json'
        if p.exists():
            r=json.loads(p.read_text(encoding='utf-8'));sid.append(dict(scenario=key,**{k:v for k,v in r.items() if k.startswith(('reported','second_solve')) or k in ('rows','tolerance_um')}))
    if sid:save(out,'arithmetic_stations.csv',sid)
    for r in values:
        if r['channels']=='uNR':print(r)
    print('rows',len(data),'defect',checks[0]['max_defect'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path);p.add_argument('--partial',action='store_true')
    p.add_argument('--out',type=Path,required=True);v=p.parse_args()
    summary(v.out,v.folder,v.partial)

