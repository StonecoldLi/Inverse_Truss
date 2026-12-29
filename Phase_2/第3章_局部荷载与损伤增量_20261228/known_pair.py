"""Offline comparison of two GIVEN single-member stiffness changes at the same forces.
Example:
python known_pair.py --a 1743:0.1 --b 1743:0.1001 --bounded --out example
This is a verification tool, not an online predictor or a way to fit measurements.
"""
from pathlib import Path
import json,sys,argparse
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'solver'))
from model_io import parse,require,simple,numeric,labels,unique_keys
from core import sha,table,dump,jread,system,np
from reanalysis import Influence
from state_distance import CertifiedSingles,assess,evaluate_pair,contrast,single_values,degree_values
from bounded import prepare,graph_states
from enclosure import upper

def parse_state(s):
    q=s.split(':')
    require(len(q)==2 and q[0].isdigit(),'Use original member number:drop, e.g. 1743:0.1')
    a,d=int(q[0]),float(q[1])
    require(simple(a) and numeric(d) and 0<d<1-1.e-8,'Use a positive ID and fraction in (0,1-1e-8)')
    return a,d

def decode(case,request,first,second):
    require(isinstance(request,dict) and set(request)=={'loads','observations'},'Supply loads and observations only')
    names=request['loads'];s=request['observations']
    require(labels(names) and all(n in case.names for n in names),'Unknown or repeated load name')
    q=case.C[[case.names.index(n) for n in names]]@case.x['F']
    require(np.isfinite(q).all(),'Non-finite combination')
    lookup={(int(case.ids['node_ids'][z//3]),'XYZ'[z%3]):i for i,z in enumerate(case.x['free'])}
    require(isinstance(s,list) and len(s)>0 and all(isinstance(v,list) and len(v)==2 and simple(v[0])
            and isinstance(v[1],str) and tuple(v) in lookup for v in s) and len(set(map(tuple,s)))==len(s),
            'Provide distinct free coordinates as [original node id, X/Y/Z]')
    bars={int(b):j for j,b in enumerate(case.ids['member_ids'])}
    states=[parse_state(k) for k in (first,second)]
    require(all(m in bars for m,d in states),'Unknown member number')
    I=list(dict.fromkeys(bars[m] for m,d in states))
    pairs=[(I.index(bars[m]),d) for m,d in states]
    return q,np.array(I),np.array([lookup[tuple(r)] for r in s]),pairs

def run(model,request,first,second,out,bounded=False):
    if not __debug__:raise RuntimeError('Run without -O')
    if out.exists():raise FileExistsError(out)
    case=parse(model)
    q=request
    F,I,S,pairs=decode(case,q,first,second)
    x=case.x
    ic=Influence(x,F,I)
    cert=CertifiedSingles(x,F,I)
    base=cert.baseline(S);rb=base.size()
    graph=[];extra={};issues=[]
    if bounded:
        cfg=jread(P/'results/bounded/bounded.json')
        try:
            require(cfg['weights_bern_abs']<.005 and len(cfg['weights'])==24,'Check filter file')
            op,_=prepare(x,cfg['cut'],True,(ic.B,ic.Bc,ic.k,ic.K))
            graph=list(graph_states(op,F,I,cfg['weights'],(1,2,4)))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            issues.append('Bounded prediction unavailable. '+str(exc))
    def evaluate(j,d):
        T,V=single_values(ic,j,d,graph)
        return assess(cert.state(j,d,S),rb,{k:v[:,S].ravel() for k,v in V.items()}),T[:,S].ravel()
    a,A=evaluate(*pairs[0]);b,B=evaluate(*pairs[1])
    if len(I)==1:
        extra={k:v[:,S].ravel() for k,v in degree_values(ic,0,pairs[0][1],pairs[1][1]).items()}
    r=evaluate_pair(rb,a,b,A,B,extra)
    gap,alternatives=contrast(a,b,A,B,extra)
    flag={1:'pass',0:'open',-1:'exceeds','':'weak'}
    rows=[]
    for key in alternatives:
        ref={'method':key}
        for prefix,z in [('A',a),('B',b)]:
            if key in z[2]:
                k=z[2][key][0]
                ref.update({prefix+'_error_norm_um':k['l2_um'],prefix+'_max_um':k['max_um'],
                     prefix+'_relative':k['rel'],prefix+'_abs_status':flag[k['absolute']],
                     prefix+'_rel_status':flag[k['relative']] if z[0].active else 'open'})
        ref.update(gap_error_norm_um=r[key+'_l2_um'],gap_max_um=r[key+'_max_um'],gap_relative=r[key+'_rel'],
                gap_abs_status=flag[r[key+'_absolute']],gap_rel_status=flag[r[key+'_relative']] if r['active'] else 'open',
                two_max_errors_um=r.get(key+'_separate_cost_um',''),
                separation_condition={1:'holds',-1:'not_met',0:'open',None:'gap_only'}[r.get(key+'_separate')])
        rows.append(ref)
    arrays=dict(baseline=base.floats(),A_ref=a[0].ball.floats(),B_ref=b[0].ball.floats(),gap_ref=gap.floats())
    arrays.update({'gap_'+k:v for k,v in alternatives.items()})
    arrays.update({'A_'+k:v for k,v in a[1].items()})
    arrays.update({'B_'+k:v for k,v in b[1].items()})
    index=[]
    for j,name in enumerate(q['loads']):
        for m,(node,axis) in enumerate(q['observations']):
            i=j*len(S)+m
            index.append(dict(load=name,node=node,axis=axis,**{k:float(c[i])*1.e6 for k,c in arrays.items()}))
    status=dict(model_sha256=sha(model),request=q,first=first,second=second,mode='M',
        positive='B minus A',units='micrometres; relative errors are fractions',warnings=issues,
        arithmetic='fixed binary bar directions, stiffnesses, combined forces and reductions; not physical or measurement uncertainty',
        absolute_threshold_um=0.01,relative_threshold=.02,noise_scale_um=float(np.sqrt(2)*1.25),
        noise_comparison={1:'at_or_below',0:'open',-1:'above'}[r['below_noise']],
        active={1:'yes',-1:'weak',0:'open'}[r['active']],
        gap_norm_um=[r['norm_lo_um'],r['norm_hi_um']],gap_radius_um=r['radius_um'],
        model_diagnostics=cert.diag,baseline_error_um=upper(base.err*10**6),
        state_A=a[0].info(),state_B=b[0].info(),
        note='Bounds apply to exact dyadic centres and actual binary method outputs. Displayed reference readings are rounded.')
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'overview.json',status);table(out/'methods.csv',rows);table(out/'readings_um.csv',index)
    return status

def default():
    return dict(loads=['C06','WX'],observations=[[j,'Z'] for j in [126,113,140,127,112,99,7,246]])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=P/'inputs/examples/G49_6.json')
    p.add_argument('--request',type=Path,help='A JSON object with loads and observations.')
    p.add_argument('--a',default='1743:0.10');p.add_argument('--b',default='1742:0.10')
    p.add_argument('--bounded',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    q=json.loads(a.request.read_bytes(),object_pairs_hook=unique_keys) if a.request else default()
    s=run(a.model,q,a.a,a.b,a.out,a.bounded)
    print(a.a,'to',a.b,s['gap_norm_um'],'um,',s['active'],s['noise_comparison'],s['warnings'])

