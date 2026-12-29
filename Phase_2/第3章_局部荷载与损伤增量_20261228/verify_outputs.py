"""Independent numerical tests of joint.py output, including derivatives if present.
Uses no reassembled response. The request and the stored 64-bit values are inputs."""
from pathlib import Path
import argparse,json,csv
from collections import Counter
from joint import parse,prepare,table,sha,dump,np,unique_keys,require
from transfer_certificate import TransferAudit,Q
def run(path,src,out,tol,_cache=None):
    require(tol>0 and not out.exists(),'New output directory and positive tolerance needed')
    q=json.loads((src/'request.json').read_bytes(),object_pairs_hook=unique_keys)
    info=json.loads((src/'summary.json').read_bytes())
    require(sha(path)==info['input_sha'],'Wrong input model')
    case=parse(path);I,S,F,weight,blocks=prepare(case,q)
    file=src/'readings_SI.npz'
    names=[a['name'] for a in q['queries']]
    with np.load(file,allow_pickle=False) as vals:
        require(np.array_equal(vals['query'],names) and np.array_equal(vals['free_index'],S) and
             list(vals['kind'])==['intact','increment','altered'],'Wrong component order')
        y=vals['displacements']
        require(y.dtype==np.float64 and y.shape==(3,len(names),len(S)) and np.isfinite(y).all(),'Bad displacement data')
    file_j=src/'derivatives.csv';jac=None
    if info.get('derivative'):
        ids=[(n,str(s),a,str(m)) for n in names for s,a in q['observations'] for m in q['candidates']]
        with file_j.open(encoding='utf-8-sig',newline='') as fp:rows=list(csv.DictReader(fp))
        require(ids==[(r['query'],r['node'],r['axis'],r['member']) for r in rows],'Wrong derivative order')
        jac=np.array([float(r['derivative_m']) for r in rows]).reshape(len(names),len(S),len(I))
        require(np.isfinite(jac).all(),'Nonfinite derivatives')
    # A checked batch may reuse targets only for identical input and request bytes.
    cache={} if _cache is None else _cache
    key=(sha(path),sha(src/'request.json'))
    if key not in cache:cache[key]=(TransferAudit(case.x,I,S,F,weight),{})
    lib,stored=cache[key]
    words={1:'pass',0:'open',-1:'exceeds'}
    records=[]
    for ids,(nodes,P,idx,d,coeff,gravity) in blocks:
        for j,row in enumerate(ids):
            if row not in stored:stored[row]=lib.evaluate(nodes[j],P[j],idx[j],d[j],coeff[j],None if gravity is None else gravity[j])
            a,b,c,g=stored[row]
            targets=[('intact','',a,y[0,row]),('increment','',b,y[1,row]),('altered','',c,y[2,row])]
            if jac is not None:
                targets.extend([('derivative',m,t,jac[row,:,k]) for k,(m,t) in enumerate(zip(q['candidates'],g))])
            for kind,member,ball,test in targets:
                step=10000 if kind=='derivative' else 1
                v=ball.compare(test,tol/10**6,step,True)
                active=ball.strong(a,step)
                v['absolute']=words[v['absolute']]
                v['relative']=words[v['relative']] if active>0 else ('weak' if active<0 else 'open')
                records.append(dict(query=names[row],field=kind,member=member,divisor=step,**v))
    totals={}
    for kind in dict.fromkeys(r['field'] for r in records):
        totals[kind]={k:dict(Counter(r[k] for r in records if r['field']==kind)) for k in ['absolute','relative']}
    ans=dict(**lib.status,input_sha=sha(path),field_sha=sha(file),derivative_sha=sha(file_j) if jac is not None else None,
         request_sha=sha(src/'request.json'),tol_um=str(tol),rel_tol='0.02',
         scope='固定已归档的二进制输入，针对同一测点的向量。导数列的绝对限值、信号及误差按折减率增加万分之一的一阶作用计算。区间以 m 计。',
         outcomes=totals)
    out.mkdir(parents=True,exist_ok=False)
    table(out/'decisions.csv',records);dump(out/'summary.json',ans)
    return totals
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--model',type=Path,required=True);a.add_argument('--run',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True);a.add_argument('--tol-um',default='0.01',type=Q)
    p=a.parse_args();print(run(p.model,p.run,p.out,p.tol_um))

