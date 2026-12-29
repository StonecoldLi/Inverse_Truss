"""Exact load/measurement table for a finite, declared set of patterns.
Command-line request format is identical to joint.py. Each distinct nonempty list
of nodal forces becomes one local force pattern. Reuse the LoadTable class for
arbitrary coefficients, in a process serving multiple requests.
"""
from joint import P,Path,parse,prepare,require,sample,np,system,factor,table,sha,dump,argparse,json,unique_keys
from load_table import LoadTable

def build(case,q):
    I,S,F,weight,blocks=prepare(case,q)
    ids={};U=[];ref={}
    for batch,(nodes,forces,idx,d,coeff,gamma) in blocks:
        for j,a in enumerate(batch):
            if len(nodes[j])==0:continue
            loc=tuple(tuple(p) for p in q['queries'][a]['points'])
            if loc not in ids:
                z=np.zeros(F.shape[1]);np.add.at(z.reshape(-1,3),nodes[j],forces[j])
                ids[loc]=len(U);U.append(z)
            ref[a]=ids[loc]
    total=F if not U else np.vstack([F,*U])
    out=[]
    for batch,(nodes,forces,idx,d,coeff,gamma) in blocks:
        C=np.zeros((len(idx),len(total)));C[:,:len(F)]=coeff
        for j,a in enumerate(batch):
            if a in ref:C[j,len(F)+ref[a]]=1.
        out.append((batch,(C,idx,d,gamma)))
    return I,S,total,weight,out

def run(src,q,out,choice='auto',jacobian=False):
    require(not out.exists(),'Use a fresh directory')
    case=parse(src);x=case.x
    I,S,F,weight,blocks=build(case,q)
    sy=system(x);ta=LoadTable(x,(*sy,factor(sy[-1])),I,S,F,weight,choice)
    T=len(q['queries']);v=np.empty((3,T,len(S)))
    if jacobian:J=np.empty((T,len(S),len(I)))
    for batch,args in blocks:
        res=ta.batch(*args,jacobian=jacobian)
        v[:,batch,:]=np.stack(res[:3])
        if jacobian:J[batch]=res[3]
    info=dict(input_sha=sha(src),requested=choice,method=ta.choice,patterns=ta.n,outputs=len(S),candidates=len(I),
              right_hand_sides=ta.rhs,bytes_for_response_tables=ta.table_bytes(),queries=T,
              units='m,N',cache_note='Cache mode also retains FE factors and input arrays. Storage here refers only to response tables.')
    names=['intact','increment','altered']
    labels=[r['name'] for r in q['queries']]
    out.mkdir(parents=True)
    dump(out/'request.json',q)
    np.savez_compressed(out/'readings_SI.npz',displacements=v,kind=np.array(names),query=np.array(labels),free_index=S)
    table(out/'readings.csv',[dict(query=t,node=node,axis=axis,**{k+'_um':v[a,r,i]*1.e6 for a,k in enumerate(names)})
           for r,t in enumerate(labels) for i,(node,axis) in enumerate(q['observations'])])
    if jacobian:
        info['derivative']='m per unit of fractional loss'
        table(out/'derivatives.csv',[dict(query=t,node=node,axis=axis,member=m,derivative_m=J[r,i,j])
          for r,t in enumerate(labels) for i,(node,axis) in enumerate(q['observations']) for j,m in enumerate(q['candidates'])])
    dump(out/'summary.json',info);return info
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path);p.add_argument('--request',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--jacobian',action='store_true')
    p.add_argument('--choice',choices=['auto','stations','loads','cache'],default='auto')
    a=p.parse_args()
    if a.model and not a.request:p.error('Supply model and request together')
    q=sample() if not a.request else json.loads(a.request.read_bytes(),object_pairs_hook=unique_keys)
    print(run(a.model or P/'inputs/examples/G49_6.json',q,a.out,a.choice,a.jacobian))

