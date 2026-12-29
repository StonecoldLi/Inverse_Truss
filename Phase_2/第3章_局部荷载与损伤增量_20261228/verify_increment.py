"""Check saved increases/decreases with exact integer residuals for B, k, F, d and DF.

    python verify_increment.py inputs/examples/G49_6.json --run results/sensor_fallback \
        --request results/recurrent/request.json --out checked_stations
    python verify_increment.py inputs/examples/G108_2.json --run results/examples/weak --out checked_field

The audit requires all approximate inverse columns, in 64-column blocks.
Do not use as a low-cost online check. Only checks the given algebraic model.
"""
from pathlib import Path
import sys,argparse,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'solver'))
from core import np,jread,read,sha,table,dump
from model_io import parse,require
from query import specified
from reanalysis import Influence
from enclosure import Q,lower,upper,Enclosure,compare_ball

def decision(a,b,t):
    if b is not None and b<=t:return 'pass'
    if a is not None and a>t:return 'exceeds'
    return 'open'
def stations(case,info,run,request):
    require(request and info.get('request_sha')==sha(request),'Use the original --request from station_delta.py')
    source=read(run/'readings.csv')
    obs=jread(request)['observations']
    idx={(int(case.ids['node_ids'][u//3]),'XYZ'[u%3]):j for j,u in enumerate(case.x['free'])}
    expected=[(name,int(n),a) for name in case.names for n,a in obs]
    seen=[(q['load'],int(q['node']),q['axis']) for q in source]
    require(len(seen)==len(set(seen)) and seen==expected and len(obs)>0,'Station row mismatch')
    return source,len(obs),[idx[(n,a)] for n,a in obs]
def audit(model,run,out,request=None):
    require(not out.exists(),'Use a fresh output path')
    start=time.perf_counter()
    case=parse(model);info=jread(run/'summary.json')
    require(info.get('input_sha')==sha(model),'Mismatched or missing input digest')
    station_mode='changes' in info
    names=case.names
    changes=info['changes' if station_mode else 'change']
    require(len(changes)>0,'Need known member reductions')
    _,I,d,DF,gamma,w=specified(case,changes,info['mode'])
    x=case.x;F=case.C@x['F']
    if station_mode:
        src,n,cols=stations(case,info,run,request)
        tol=Q(str(info['tolerance_um']));require(tol>0,'Invalid absolute tolerance')
        path=run/'readings.csv'
    else:
        require(request is None,'Specify --request only for a station_delta result')
        path=run/'fields_SI.npz'
        with np.load(path,allow_pickle=False) as z:
            for k,v in [('free',x['free']),('fixed',x['fixed']),('load',np.asarray(names)),('node_ids',case.ids['node_ids']),
                        ('member_ids',case.ids['member_ids']),('F',F+DF)]:
                require(np.array_equal(z[k],v),'Row order or force mismatch: '+k)
            pred=[z['d'+k] for k in 'uNR']
            for a,r in zip(pred,(len(x['free']),len(case.ids['member_ids']),len(x['fixed']))):
                require(a.shape==(len(names),r) and a.dtype==np.float64 and np.isfinite(a).all(),'Invalid channel dimensions or values')
    ic=Influence(x,F,I,weight=w)
    a=ic.delta(I,d,gamma)[0]
    check=Enclosure(ic);res=[]
    for l,(C,rd) in enumerate(check.evaluate(I,d,DF,a)):
        if station_mode:
            u,s,b=C[0];r=b*10**6
            for j,v in enumerate(src[l*n:(l+1)*n]):
                centre=Q(u[cols[j]]*10**6,1<<s)
                row=dict(load=names[l],node=v['node'],axis=v['axis'],rD_N=upper(rd),
                         solution_min_um=lower(centre-r),solution_max_um=upper(centre+r),radius_um=upper(r))
                for key in ['delta_um','refactor_um']:
                    if key not in v:continue
                    # The delivered decimal string in micrometres is checked literally.
                    err=abs(centre-Q(v[key]))
                    lo,hi=max(Q(0),err-r),err+r
                    label='reported' if key=='delta_um' else 'second_solve'
                    row.update({label+'_um':v[key],label+'_min_error_um':lower(lo),label+'_max_error_um':upper(hi),
                                label+'_verdict':decision(lo,hi,tol)})
                res.append(row)
        else:
            for j,k in enumerate('uNR'):
                (lo,hi),bounds=compare_ball(*C[j],{'saved':pred[j][l]})
                v,z,r,t=bounds['saved']
                res.append(dict(load=names[l],channel=k,unit='m' if k=='u' else 'N',rD_N=upper(rd),radius=upper(C[j][2]),
                     solution_norm_min=lower(lo),solution_norm_max=upper(hi),
                     abs_error_min=lower(v),abs_error_max=upper(z),
                     rel_error_min=lower(r) if r is not None else '',rel_error_max=upper(t) if t is not None else '',
                     at_2pct=decision(r,t,Q(1,50)),at_1e_7=decision(r,t,Q(1,10**7))))
    result=dict(**check.diagnostics(),input_sha=sha(model),file_sha=sha(path),run_sha=sha(run/'summary.json'),
                mode=info['mode'],changes=changes,rows=len(res),elapsed_s=time.perf_counter()-start,
                scope='固定 B、Bc、k、F、ΔF、d 二进制输入。只核对增量。界值需以 binary64 读回。未计几何、荷载与观测不确定性。')
    if station_mode:
        result.update(tolerance_um=float(tol),request_sha=sha(request),target='station component as printed in micrometres')
        for s in ['reported','second_solve']:
            if s+'_verdict' not in res[0]:continue
            result[s+'_max_lower_um']=max(z[s+'_min_error_um'] for z in res)
            result[s+'_max_upper_um']=max(z[s+'_max_error_um'] for z in res)
            for h in ['pass','exceeds','open']:
                result[s+'_'+h]=sum(z[s+'_verdict']==h for z in res)
    else:
        result['target']='saved binary64 increments in fields_SI.npz, relative 2-norm'
        for col in ('at_2pct','at_1e_7'):
            result[col]={h:sum(z[col]==h for z in res) for h in ('pass','exceeds','open')}
    out.mkdir(parents=True,exist_ok=False)
    table(out/'bounds.csv',res);dump(out/'summary.json',result)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('model',type=Path);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--request',type=Path);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();v=audit(a.model,a.run,a.out,a.request)
    print(v['target'],v.get('reported_pass',v.get('at_1e_7')),v['rows'])

