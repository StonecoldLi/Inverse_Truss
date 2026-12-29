"""Vary local forces, background coefficients, known changes and bare gravity together.
All user-visible IDs are the source model IDs. Positive z points upwards.
"""
from pathlib import Path
import argparse,sys,json
from collections import defaultdict
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'solver'))
from core import system,factor,from_u,np,sha,table,dump
from model_io import parse,require,simple,numeric,labels,unique_keys
from reanalysis import refactor_change
from joint_load import JointResponse

def sample():
    return dict(units='m,N',observations=[[j,'Z'] for j in [126,113,140,127,112,99,7,246]],
      candidates=[1743,1742,911,4,6,10,12,184,63,971,1200,1186],background=['C06','WX'],
      queries=[
          dict(name='patch_M',mode='M',coeff=[1.,-.20],points=[[127,120.,100.,-400.],[140,0.,-150.,-600.]],
               changes=[[1743,.10],[1742,.03],[911,.005],[4,.08]]),
          dict(name='patch_G',mode='G',coeff=[1.,-.20],points=[[127,120.,100.,-400.],[140,0.,-150.,-600.]],
               changes=[[1743,.10],[1742,.03],[911,.005],[4,.08]]),
          dict(name='pair_M',mode='M',coeff=[0.,0.],points=[[112,0.,0.,500.],[99,0.,0.,-500.]],
               changes=[[6,.25],[63,.1],[1743,.002],[1742,.01]]),
          dict(name='one_M',mode='M',coeff=[0.,0.],points=[[127,0.,0.,-1000.]],changes=[[1743,.01]]),
          dict(name='only_C06',mode='M',coeff=[1.,0.],points=[],changes=[[1743,.0001]])])

def prepare(case,q):
    require(isinstance(q,dict) and set(q)=={'units','observations','candidates','background','queries'} and q['units']=='m,N',
        'Use the sample joint request schema. Unit m,N.')
    names=q['background'];s=q['observations'];u=q['candidates']
    require(labels(names) and all(n in case.names for n in names),'Invalid load label')
    keys=[case.names.index(n) for n in names]
    C=case.C[keys];F=C@case.x['F']
    ni={int(v):j for j,v in enumerate(case.ids['node_ids'])}
    bi={int(v):j for j,v in enumerate(case.ids['member_ids'])}
    require(isinstance(u,list) and len(u) and all(simple(v) and v in bi for v in u)
            and len(set(u))==len(u),'Use distinct candidate members')
    lookup={m:i for i,m in enumerate(u)}
    coords={(int(case.ids['node_ids'][z//3]),'XYZ'[z%3]):j for j,z in enumerate(case.x['free'])}
    require(isinstance(s,list) and len(s) and all(isinstance(v,list) and len(v)==2 and simple(v[0]) and isinstance(v[1],str)
            and tuple(v) in coords for v in s) and len(set(map(tuple,s)))==len(s),'Select distinct free coordinates')
    S=np.array([coords[tuple(v)] for v in s]);I=np.array([bi[m] for m in u])
    Q=q['queries']
    require(isinstance(Q,list) and len(Q) and all(isinstance(a,dict) and set(a)=={'name','mode','points','coeff','changes'} for a in Q)
            and labels([r['name'] for r in Q]),'Each query needs a distinct label, mode, points, coeff and changes')
    groups=defaultdict(list);weight=None
    for t,a in enumerate(Q):
        pts=a['points'];change=a['changes']
        require(a['mode'] in ('M','G'),'Only M and G allowed')
        require(isinstance(a['coeff'],list) and len(a['coeff'])==len(names) and all(numeric(z) for z in a['coeff']),
            'Supply all coefficients')
        if a['mode']=='G':
            require(bool(case.gravity),'Declare bare gravity on the model before G')
            weight=case.gravity['density_kg_m3'],case.gravity['acceleration_m_s2']
        require(isinstance(pts,list) and all(isinstance(z,list) and len(z)==4 and simple(z[0]) and z[0] in ni
                and all(numeric(v) for v in z[1:]) for z in pts),'Each point needs node ID, Fx, Fy, Fz')
        require(isinstance(change,list) and len(change) and all(isinstance(z,list) and len(z)==2 and simple(z[0]) and z[0] in lookup
                and numeric(z[1]) and 0.<z[1]<1.-1.e-8 for z in change)
                and len({z[0] for z in change})==len(change),'Use unique members from the candidate set')
        groups[(len(pts),len(change),a['mode'])].append(t)
    blocks=[]
    for (n,r,mode),ids in groups.items():
        nodes=np.asarray([[ni[p[0]] for p in Q[j]['points']] for j in ids],int)
        P=np.array([[p[1:] for p in Q[j]['points']] for j in ids],float).reshape((len(ids),n,3))
        idx=np.array([[lookup[w] for w,v in Q[j]['changes']] for j in ids],int)
        d=np.array([[v for w,v in Q[j]['changes']] for j in ids],float)
        coeff=np.array([Q[j]['coeff'] for j in ids],float)
        gravity=coeff@C[:,case.basic.index(case.gravity['basic'])] if mode=='G' else None
        blocks.append((ids,(nodes,P,idx,d,coeff,gravity)))
    return I,S,F,weight,blocks

def run(src,q,out,verify=False,jacobian=False,method='fe',steps=2):
    require(not out.exists(),'New output directory required')
    case=parse(src);x=case.x
    I,S,F,weight,blocks=prepare(case,q)
    require(method in ('fe','band','standard'),'Unknown response basis')
    extra={}
    if method=='fe':
        b,c,k,K=system(x);lu=factor(K)
        lib=JointResponse(x,(b,c,k,K,lu),I,S,F,weight)
    else:
        from output_space import fit
        lib,extra=fit(x,I,S,F,weight,steps,'weights' if method=='band' else 'standard')
        if verify:b,c,k,K=system(x);lu=factor(K)
    T=len(q['queries']);v=np.zeros((3,T,len(S)));ref=np.zeros_like(v) if verify else None
    if jacobian:
        Jout=np.zeros((T,len(S),len(I)))
        Jref=np.zeros_like(Jout) if verify else None
    for ids,args in blocks:
        result=lib.batch(*args,jacobian=jacobian)
        v[:,ids,:]=np.array(result[:3])
        if jacobian:Jout[ids]=result[3]
        if verify:
            nodes,P,idx,d,coeff,gamma=args
            for j,row in enumerate(ids):
                f=(coeff[j:j+1]@F).copy()
                np.add.at(f.reshape(-1,3),nodes[j],P[j])
                Y=from_u(x,f,lu.solve(f[:,x['free']].T.copy()).T,b,c,k)
                df=np.zeros_like(f)
                J=I[idx[j]]
                if gamma is not None:
                    a=.5*gamma[j]*weight[0]*weight[1]*x['area_m2'][J]*x['length_m'][J]*d[j]
                    np.add.at(df.reshape(-1,3)[:,2],x['connectivity'][J].ravel(),np.repeat(a,2))
                dy,full,di=refactor_change(x,f,b,c,k,Y,J,d[j],df)
                if jacobian:
                    D=b[I].toarray()
                    rhs=D.T*((D@full[0][0])*k[I])[None,:]
                    if gamma is not None:
                        U=np.zeros((x['xyz_m'].size,len(I)))
                        for h,bar in enumerate(I):
                            U[x['connectivity'][bar]*3+2,h]=.5*gamma[j]*weight[0]*weight[1]*x['area_m2'][bar]*x['length_m'][bar]
                        rhs+=U[x['free']]
                    Jref[row]=di[2].solve(np.asfortranarray(rhs))[S]
                ref[:,row,:]=np.stack([arr[0][0,S] for arr in [Y,dy,full]])
    data=[];rows=[]
    names=['intact','increment','altered']
    for t,(label,a) in enumerate((v['name'],v) for v in q['queries']):
        row=dict(query=label,mode=a['mode'],point_count=len(a['points']),changes=len(a['changes']),
                max_change_um=abs(v[1,t]).max()*1.e6)
        if verify:
            for z,w in enumerate(names):row[w+'_max_error_um']=abs(v[z,t]-ref[z,t]).max()*1.e6
        rows.append(row)
        for i,(node,axis) in enumerate(q['observations']):
            m=dict(query=label,node=node,axis=axis)
            for z,w in enumerate(names):
                m[w+'_um']=v[z,t,i]*1.e6
                if verify:m[w+'_FE_um']=ref[z,t,i]*1.e6
            data.append(m)
    result=dict(input_sha=sha(src),method=method,steps=steps if method!='fe' else None,basis=extra,queries=T,components=len(S),candidates=len(I),blocks=len(blocks),
        column_count=len(S)+len(I),array_bytes=lib.bytes(),verified=verify,units='m,N',
        meaning='固定测点、指定杆集、已知节点力和折减。increment 表示在同一给定背景及局部外力下受损减完好的读数。G 还扣除给定裸杆重量变化。')
    if verify:
        result['max_abs_m']=abs(ref-v).max()
        if jacobian:result['jac_max_abs_m']=float(abs(Jref-Jout).max())
        require(np.isfinite(ref).all(),'Nonfinite reference values')
    out.mkdir(parents=True,exist_ok=False);dump(out/'request.json',q)
    table(out/'readings.csv',data);table(out/'queries.csv',rows)
    np.savez_compressed(out/'readings_SI.npz',displacements=v,kind=np.array(names),
       query=np.array([a['name'] for a in q['queries']]),free_index=S,**({'reassembled':ref} if verify else {}))
    if jacobian:
        result['derivative']='m per unit fractional loss. All candidate columns in request order.'
        dz=[]
        for t,query in enumerate(q['queries']):
            for i,(node,axis) in enumerate(q['observations']):
                for j,member in enumerate(q['candidates']):
                    h=dict(query=query['name'],node=node,axis=axis,member=member,derivative_m=Jout[t,i,j])
                    if verify:h.update(FE_derivative_m=Jref[t,i,j],abs_error_m=abs(Jout[t,i,j]-Jref[t,i,j]))
                    dz.append(h)
        table(out/'derivatives.csv',dz)
    dump(out/'summary.json',result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path);p.add_argument('--request',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--verify',action='store_true')
    p.add_argument('--jacobian',action='store_true',help='Per unit fractional reduction, for all candidate members')
    p.add_argument('--method',choices=['fe','band','standard'],default='fe')
    p.add_argument('--steps',type=int,choices=[1,2,4],default=2)
    a=p.parse_args()
    if a.model and not a.request:p.error('Supply the request for your model')
    q=sample() if not a.request else json.loads(a.request.read_bytes(),object_pairs_hook=unique_keys)
    ans=run(a.model or P/'inputs/examples/G49_6.json',q,a.out,a.verify,a.jacobian,a.method,a.steps)
    print(ans)

