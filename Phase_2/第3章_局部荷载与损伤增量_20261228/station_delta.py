"""Measured-direction displacement increments for given stiffness losses.
Select the first of 1/2/4 cycles meeting a prescribed per-component
absolute tolerance at every requested load. No observed response enters.
The upper bound is mathematical under its stated hypotheses, not a bound
on floating-point error. FE fallback is not counted as graph acceptance.
"""
from pathlib import Path
import sys,argparse
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'solver'))
from core import np,jread,dump,table,exact,sp,sha
from query import specified,change_tuple,BANDS
from model_io import parse,simple,require
from bounded import prepare,graph_states
from posterior import Channels
from reanalysis import Influence,refactor_change
from refine import IterativeAccuracy

def main(case,readings,changes,mode,tolerance,out,verify,hashes=None):
    require(len(changes)>0 and np.isfinite(tolerance) and tolerance>0 and not out.exists(),
            'Specify changes, positive micrometre tolerance and new output location')
    _,I,d,DF,gamma,weight=specified(case,changes,mode)
    x=case.x;F=case.C@x['F'];nodes=case.ids['node_ids']
    index={(int(nodes[r//3]),'XYZ'[r%3]):t for t,r in enumerate(x['free'])}
    require(isinstance(readings,list) and len(readings)>0 and all(isinstance(v,list) and len(v)==2 and
        simple(v[0]) and isinstance(v[1],str) and tuple(v) in index for v in readings),'Expected [original node, free direction] pairs')
    obs=np.array([index[tuple(v)] for v in readings])
    require(len(obs)==len(set(obs)),'Repeated component')
    info=dict(mode=mode,changes=changes,tolerance_um=tolerance,loads=len(F),components=len(obs),
              meaning='误差界基于精确算术和谱下限。只约束给定测点的位移增量，不含仪器误差或模型偏差。')
    if hashes:info.update(hashes)
    cfg=jread(BANDS);rows=[];step=0;fallback='Absolute error estimate exceeds requested limit'
    preview=None;lim=None;pick=None
    try:
        op,h=prepare(x,cfg['cut'],True)
        info['spectral_test']=h
        station=Channels(op,obs,cfg['cut'])
        for j,ic in graph_states(op,F,I,cfg['weights'],(1,2,4),weight):
            D=ic.delta(I,d,gamma)
            v=station.change(station.baseline(F,ic.Y),I,d,DF,D)
            limits=v['energy'][:,None]*station.row[None,:]*1.e6
            flag=(np.isfinite(limits)&(limits<=tolerance)).all(1)
            for t,key in enumerate(case.names):
                rows.append(dict(steps=j,load=key,largest_bound_um=limits[t].max(),
                         channels_passed=int((limits[t]<=tolerance).sum()),all_passed=int(flag[t])))
            preview=D[0][:,obs]*1.e6
            if flag.all() and np.isfinite(preview).all():
                step=j;lim=limits;pick=preview
                break
    except (ValueError,RuntimeError,np.linalg.LinAlgError,sp.linalg.ArpackNoConvergence) as ex:
        fallback='No conditional bound: '+str(ex)
    if not step:
        inf=Influence(x,F,I,weight=weight)
        app=inf.delta(I,d,gamma)
        result,_,_=IterativeAccuracy(inf).delta(I,d,gamma,app,DF)
        pick=result[0][:,obs]*1.e6
        info['fallback_reason']=fallback
    require(np.isfinite(pick).all(),'Check finite solutions before use')
    info.update(steps_accepted=step or None,source='graph' if step else 'refined_FE',conditional_acceptance=bool(step),
                peak_cap_um=None if not step else float(lim.max()))
    if verify:
        y,sy=exact(x,F,True)
        target=refactor_change(x,F,*sy[:3],y,I,d,DF)[0][0][:,obs]*1.e6
        err=abs(pick-target)
        info.update(max_error_um=float(err.max()),observed_within_tolerance=bool(err.max()<=tolerance),
                    bound_violations=None if lim is None else int((err>lim).sum()))
    ans=[]
    for t,key in enumerate(case.names):
        for j,(node,axis) in enumerate(readings):
            r=dict(load=key,node=node,axis=axis,method=info['source'],delta_um=pick[t,j],
                   cap_um=None if lim is None else lim[t,j])
            if verify:r.update(refactor_um=target[t,j],error_um=err[t,j])
            ans.append(r)
    out.mkdir(exist_ok=False,parents=True)
    table(out/'readings.csv',ans)
    if rows:table(out/'steps.csv',rows)
    dump(out/'summary.json',info)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--change',required=True,type=change_tuple,action='append')
    p.add_argument('--mode',choices=['M','G'],default='M')
    p.add_argument('--tol-um',type=float,default=.01)
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    q=main(parse(a.model),jread(a.request)['observations'],a.change,a.mode,a.tol_um,a.out,a.verify,dict(input_sha=sha(a.model),request_sha=sha(a.request)))
    print(q['source'],q['steps_accepted'],q['peak_cap_um'],q.get('max_error_um'))

