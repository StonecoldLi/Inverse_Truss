"""Offline, tolerance-driven use of joint.py. Never treats weak or open as relative passes."""
import argparse,sys,json
from pathlib import Path
from joint import run as predict, prepare,parse,table,dump,sha,unique_keys,require,np
from verify_outputs import run as audit,Q
NEED=dict(increment=('increment',),displacements=('intact','increment','altered'),
          sensitivity=('increment','derivative'),all=('intact','increment','altered','derivative'))
def judge(totals,need,policy):
    metrics=dict(absolute_failed=0,absolute_open=0,relative_failed=0,relative_open=0,weak=0)
    for k in NEED[need]:
        a=totals[k]['absolute'];r=totals[k]['relative']
        require(sum(a.values())==sum(r.values())>0,'Incomplete target set')
        metrics['absolute_failed']+=a.get('exceeds',0);metrics['absolute_open']+=a.get('open',0)
        metrics['relative_failed']+=r.get('exceeds',0);metrics['relative_open']+=r.get('open',0)
        metrics['weak']+=r.get('weak',0)
    accept=not (metrics['absolute_failed'] or metrics['absolute_open'])
    if policy!='absolute':accept=accept and not (metrics['relative_failed'] or metrics['relative_open'])
    if policy=='strict':accept=accept and not metrics['weak']
    return metrics,bool(accept)
def run(model,request,out,tol=Q(1,100),need='all',policy='signal',route='band'):
    require(need in NEED and route in ('fe','band') and policy in ('absolute','signal','strict') and tol>0,'Unknown contract')
    require(not out.exists(),'Use a new output directory')
    q=json.loads(request.read_bytes(),object_pairs_hook=unique_keys)
    case=parse(model);prepare(case,q)
    out.mkdir(parents=True)
    steps=[('fe',None)]
    if route=='band':steps=[('band',1),('band',2),('band',4)]+steps
    memo={};trials=[];answer=None;verdict='unresolved'
    for method,count in steps:
        key=method+(str(count) if count else '')
        sub=out/key;cert=out/(key+'_check')
        row=dict(method=method,steps=count,absolute_failed=None,absolute_open=None,relative_failed=None,relative_open=None,weak=None,
                 accepted=False,reason='',result=key,check=cert.name)
        trials.append(row)
        try:predict(model,q,sub,False,'derivative' in NEED[need],method,count)
        except (ValueError,np.linalg.LinAlgError) as error:
            row.update(result='',check='',reason='calculation_not_available: '+str(error));continue
        try:totals=audit(model,sub,cert,tol,memo)
        except (ValueError,np.linalg.LinAlgError) as error:
            row.update(check='',reason='no_independent_enclosure: '+str(error));break
        info,ok=judge(totals,need,policy)
        row.update(**info,accepted=ok)
        if ok:
            row['reason']='requirements_met';answer=key;verdict='accepted'
            break
        if info['weak'] and policy=='strict':
            row['reason']='weak_signal_blocks_strict_guarantee';verdict='weak_signal';break
        row['reason']='requirements_not_met'
        if method=='fe' and (info['absolute_failed'] or (policy!='absolute' and info['relative_failed'])):verdict='exceeds'
    result=dict(decision=verdict,accepted=answer is not None,selected=answer,
         required=list(NEED[need]),policy=policy,route=route,abs_um=str(tol),relative='0.02' if policy!='absolute' else None,
         attempts=len(trials),model_sha=sha(model),request_sha=sha(request),
         scope='逐项核对同一份请求。只对 required 所列输出作决定。signal 对弱项仅要求绝对差。导数绝对差按折减率变化万分之一的一阶项计。')
    table(out/'attempts.csv',trials);dump(out/'decision.json',result)
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--model',required=True,type=Path);a.add_argument('--request',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path);a.add_argument('--need',choices=list(NEED),default='all')
    a.add_argument('--tol-um',default='0.01',type=Q)
    a.add_argument('--policy',choices=['signal','absolute','strict'],default='signal')
    a.add_argument('--route',choices=['band','fe'],default='band')
    z=a.parse_args()
    ans=run(z.model,z.request,z.out,z.tol_um,z.need,z.policy,z.route);print(ans)
    if not ans['accepted']:sys.exit(2)

