"""Compute an independent numerical enclosure of saved joint.py displacement increments.
Use the same input file. Does not certify derivatives or modeling uncertainty.
"""
from pathlib import Path
import argparse,json
from joint import parse,prepare,table,sha,dump,np,unique_keys,require
from row_certificate import RowAudit,Q,lower,upper,verdict

def run(path,src,out,tol):
    require(tol>0 and not out.exists(),'New output directory and positive tolerance needed')
    q=json.loads((src/'request.json').read_bytes(),object_pairs_hook=unique_keys)
    info=json.loads((src/'summary.json').read_bytes())
    require(sha(path)==info['input_sha'],'Input differs from paired calculation')
    case=parse(path);I,S,F,weight,blocks=prepare(case,q)
    Y=src/'readings_SI.npz'
    with np.load(Y,allow_pickle=False) as v:
        names=[a['name'] for a in q['queries']]
        require(np.array_equal(v['query'],names) and np.array_equal(v['free_index'],S) and
             list(v['kind'])==['intact','increment','altered'],'Mismatched labels or component order')
        y=v['displacements'][1]
        require(y.dtype==np.float64 and y.shape==(len(names),len(S)) and np.isfinite(y).all(),'Bad dimensions or dtype')
    lib=RowAudit(case.x,I,S,F,weight)
    marks=[];records=[]
    for ids,(nodes,P,idx,d,coeff,gravity) in blocks:
        for j,row in enumerate(ids):
            ball=lib.centre(nodes[j],P[j],idx[j],d[j],coeff[j],None if gravity is None else gravity[j])
            a,b,t=verdict(ball,y[row],tol/10**6)
            label={0:'open',-1:'exceeds',1:'pass'}[t]
            z,p,r=ball
            marks.append(dict(query=names[row],mode=q['queries'][row]['mode'],max_error_low_um=lower(a*10**6),
                 max_error_high_um=upper(b*10**6),radius_um=upper(r*10**6),decision=label))
            for i,(n,k) in enumerate(q['observations']):
                val=Q(z[i],1<<p)
                records.append(dict(query=names[row],node=n,axis=k,lo_um=lower((val-r)*10**6),
                         hi_um=upper((val+r)*10**6),calculated_m=y[row,i]))
    result=dict(**lib.status,input_sha=sha(path),request_sha=sha(src/'request.json'),field_sha=sha(Y),
           scope='只判定给定离散输入下二进制存档位移增量的分量绝对误差。荷载基向量、局部力、系数、各杆满额端点重力、重力系数与折减为二进制输入，按精确线性组合定义目标。',
           tol_um=str(tol),verdicts={k:sum(v['decision']==k for v in marks) for k in ('pass','exceeds','open')})
    out.mkdir(parents=True,exist_ok=False)
    table(out/'outputs.csv',records);table(out/'cases.csv',marks);dump(out/'summary.json',result)
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--model',type=Path,required=True)
    a.add_argument('--run',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--tol-um',default='0.01',type=Q)
    p=a.parse_args();r=run(p.model,p.run,p.out,p.tol_um)
    print(r['verdicts'])

