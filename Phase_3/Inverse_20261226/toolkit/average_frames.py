"""Convert independent paired or unbalanced raw frames to sufficient statistics.
The resulting sd_frame denotes *one equivalent independent frame*, in um or ue.
"""
from inverse import *
def average(rows):
    keys=['load','kind','id1','axis','unit','sd_frame']
    sets={};consistency={}
    for v in rows:
        state=v['state'];check(state in ('healthy','current'),'state')
        j=int(v['rep']);val=float(v['value']);sd=float(v['sd_frame'])
        check(j>=1 and np.isfinite(val) and np.isfinite(sd) and sd>0,'rep, value or noise')
        k=tuple(v[h] for h in keys[:-1])
        check((v['kind']=='node' and v['unit']=='um' and v['axis'] in ('X','Y','Z')) or
              (v['kind']=='strain' and v['unit']=='ue' and v['axis']=='axial'),'raw units')
        item=sets.setdefault(k,{'healthy':{},'current':{},'sd':sd})
        check(item['sd']==sd and j not in item[state],'inconsistent precision or duplicate frame')
        item[state][j]=val
    result=[];check(sets,'no raw frames')
    for k,item in sets.items():
        r=dict(zip(keys,k));n=[]
        for state in ('healthy','current'):
            v=item[state];N=len(v);n.append(N)
            check(N and set(v)==set(range(1,N+1)),'missing frame or partner')
            r[state]=math.fsum(v.values())/N;r['n_'+state]=N
        pair=tuple(n)
        check(consistency.setdefault(k[0],pair)==pair,'incomplete acquisition within load')
        r['sd_frame']=item['sd']*math.sqrt((1/n[0]+1/n[1])/2.)
        result.append({f:r[f] for f in keys+['healthy','current','n_healthy','n_current']})
    check(reading_count(result)==len(rows),'read count mismatch');return result
def write(rows,dest):
    with dest.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();rows=average(csv_in(a.raw));write(rows,a.out)
    print(reading_count(rows),'raw readings ->',len(rows),'paired channels')

