"""Reconstruct the principal time comparisons independently, without pandas.
Use raw cycles (nanoseconds and repeat counts) and real cumulative times.
Checks known scenarios, not general claims of faster execution on other devices.
"""
import csv, argparse, math
from pathlib import Path
from statistics import median
from collections import defaultdict
P=Path(__file__).resolve().parents[1]

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:yield from csv.DictReader(fp)
def save(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,list(rows[0]));w.writeheader();w.writerows(rows)
def close(x,y):return math.isclose(float(x),float(y),rel_tol=5.e-12,abs_tol=1.e-14)
def load(root):
    measurements={};models=defaultdict(set);coordinates={}
    for k in ['moving','state','e2e','field','selected','dual','catalog','joint','columns','sequence']:
        t=defaultdict(dict)
        for x in read(root/(('time_'+k) if k!='sequence' else k)/'raw.csv'):
            g=x['g'];models[k].add(g)
            if k!='sequence':
                r=(g,x['scenario'],x['stage'],int(x['batch']),int(x['rank']),x['output'],x['method'])
                ms=int(x['ns'])/int(x['repeats'])/1.e6
            else:
                r=(g,int(x['menu']),x['output'],int(x['prefix']),x['method'])
                ms=float(x['ms'])
                assert int(x['observed'])==coordinates.setdefault((g,x['output']),int(x['observed']))
            assert ms>0 and close(ms,x['ms'])
            c=int(x['cycle']);assert c not in t[r]
            t[r][c]=ms
        assert min(map(len,t.values()))>=7
        measurements[k]={r:median(d.values()) for r,d in t.items()}
    return measurements,models,coordinates
def recompute(root):
    t,groups,nd=load(root)
    grids=['G'+str(i) for i in range(25,55)];tri=['G'+str(i) for i in range(100,110)]
    rows=[]
    def add(gs,k,q,first,second):
        def calc(g,key):
            if key=='fullU_fastest':return min(calc(g,z) for z in ('fullU_then_select','fullU_gather','fullU_select_first'))
            if key=='auto':return calc(g,'loads' if q[0]+2<=nd[g,q[1]] else 'stations')
            return t[k][(g,*q,key)]
        A=[calc(g,first) for g in gs];B=[calc(g,second) for g in gs]
        v=[a/b for a,b in zip(A,B)]
        rows.append(dict(test=k,condition=' '.join(map(str,q)),a=first,b=second,na=len(A),
              a_ms=median(A),b_ms=median(B),paired_median=median(v),faster=sum(b<a for a,b in zip(A,B))))
    add(grids,'moving',('moving','query',1,0,'vertical8'),'point_FE','point_adjoint')
    add(grids,'state',('state','query',32,4,'obs'),'fullU_fastest','FE_selected')
    for w,n in [('local',16),('regular',30)]:
        for bar in ['GNN11','Band2','guard4']:add(grids,'e2e',(w,'end_to_end',n,0,'UNR'),'FE',bar)
    for gs in (grids,tri):
        for w in ['vertical8','obs']:
            add(gs,'dual',('all_members','setup',1,1,w),'both','reciprocal')
            add(gs,'selected',('all_members','setup',1,1,w),'dual','selected')
    for bar in ('network','trained2','trained4'):
        add(grids,'columns',('columns','setup',1,4,'vertical8'),'direct',bar)
    for obs in ('vertical8','xyz35'):
        for k in ['patch_M','patch_M_J']:
            for m in (1,32):add(grids,'joint',(k,'query',m,4,obs),'R','H')
        for menu in (0,8,32):
            for c in ((1,4,16,32) if not menu else (32,)):
                add(grids,'sequence',(menu,obs,c),'R' if not menu else 'cache','H' if not menu else 'auto')
    assert len(rows)==39
    return rows
def check(primary,other,log,dest):
    allrows=[]
    v=[*read(log/'两次计时对照.csv'),*read(log/'局部换载与连续计算两次计时对照.csv')]
    assert len(v)==78
    for i,root in enumerate([primary,other]):
        r=recompute(root)
        for values,ref in zip(r,v[i::2]):
            for key,col in [('na','总数'),('faster','乙较快'),('a_ms','甲毫秒'),('b_ms','乙毫秒'),('paired_median','时间比甲除以乙')]:
                assert close(values[key],ref[col]),(values,key,col,ref[col])
            allrows.append(dict(计算=ref['计算'],试验=ref['试验'],**values,checked=1))
    save(dest/'计时原始轮次核对.csv',allrows)
    print('Reconstructed 39 comparisons in each of two runs from raw rounds.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();log=P/'refine-logs'/'独立复算'
    check(P/'results',log/'计时复测',log,a.out)

