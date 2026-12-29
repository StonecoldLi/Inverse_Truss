"""Run an O-group full-field predictor on a supplied JSON case; fixed coefficients across all loads.
There is no inference of damage and no silent replacement of the estimate by the reference.
"""
from pathlib import Path
import argparse,sys
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'solver'),str(P/'experiments')]
from model_io import require,parse
from query import write,energy_caps
from core import jread,sha,exact,np
from response import audit_response
from graph_filter import cycles
from bounded import prepare,joint_check,total_bounds
from reanalysis import lower_bound
from bounded_fit import proof
ARMS=['standard']+[g+'_'+b+'_'+c for g in ['old','mix'] for b in ['avg','bar'] for c in ['convex','direct']]
def run(case,arm,steps,verify):
    require(__debug__,'Use Python without -O')
    require(arm in ARMS and steps in (1,2),'Choose one of the O models and 1 or 2 corrections')
    f=P/'results/pressure_fit/coefficients.json'
    weights=jread(f)[arm]['weights']
    require(len(weights)==24 and np.isfinite(weights).all(),'Invalid coefficients')
    # Explicitly verify the residual polynomial of the coefficients read from disk.
    bounds=proof(weights)
    require(all(t['checked']==1 for t in bounds),'Bernstein verification failed; use solver/query.py --method fe')
    x=case.x;F=case.C@x['F']
    op,meta=prepare(x,.04,True)
    Y=next(cycles(op,F,weights,(steps,)))[1]
    _,mu,_=lower_bound(op.K)
    first=total_bounds(x,op.sy,F,Y,mu)
    second=energy_caps(op,Y,mu,.005**steps)
    cap=[np.minimum(a,b) for a,b in zip(first,second)]
    cond=joint_check(Y,cap).all(axis=1)
    member_cap=cap[0][:,None]*np.sqrt(mu*op.k)[None,:]
    member_cap+=np.maximum(1.e-6,1.e-10*abs(Y[1]).max(axis=0))
    meta0=dict(requested=arm,used='band',mode='H',steps=steps,change=[],refined=False,verified=verify,
          coefficient_arm=arm,coefficient_file_sha256=sha(f),cut=.04,setup=meta,
          bernstein_upper=max(max(abs(t['low']),abs(t['high'])) for t in bounds),mu_N_m=mu,
          precheck=dict(total_ok=int(sum(cond)),n=len(F),insufficient=[k for k,v in zip(case.names,cond) if not v]))
    ans=dict(case=case,info=meta0,Y=Y,delta=None,deriv=None,audit=audit_response(case,Y,'band'),
             reference=exact(x,F) if verify else None,increment_reference=None,
             total_bound=cap,delta_bound=None,member_cap=member_cap,force=F,order=np.array([],dtype=int))
    return ans
def execute(src,out,arm,steps,verify):
    result=run(parse(src),arm,steps,verify)
    info=write(out,src,result)
    # Show the distinction between the bound, measured accuracy and envelope control.
    f=out/'说明.md'
    s=f.read_text(encoding='utf-8')
    lines=s.splitlines()
    lines[2]=f'本次对 {info["nodes"]} 个节点、{info["bars"]} 根杆和 {info["loads"]} 个给定工况，统一使用 {arm} 系数，修正 {steps} 次。'
    msg=['',f'在数值谱检验和精确算术假设下，{info["precheck"]["total_ok"]}/{info["loads"]} 个工况可由总量界预先确认。区间未决的杆件见 envelopes.csv。结果未自动替换。',
         '请核对 summary.json 中的 precheck.insufficient。限值未决不代表已经出现同等误差。需要复核时使用稀疏有限元。']
    lines[4:4]=msg
    f.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return info
if __name__=='__main__':
    c=argparse.ArgumentParser(description='Local-load training contrast. Undamaged static fields only. SI units.')
    c.add_argument('model',type=Path)
    c.add_argument('--arm',choices=ARMS,default='mix_avg_convex')
    c.add_argument('--steps',type=int,choices=[1,2],default=1)
    c.add_argument('--verify',action='store_true',help='Include separate FE results and control loss')
    c.add_argument('--out',required=True,type=Path)
    a=c.parse_args()
    p=execute(a.model,a.out,a.arm,a.steps,a.verify)
    print(a.arm,a.steps,'loads',p['loads'],'prechecked',p['precheck']['total_ok'],'FE checked',p.get('total_hits','off'))

