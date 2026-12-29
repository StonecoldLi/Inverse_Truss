"""Commercial cross-check, on demand. By default only re-reads previously solved jobs."""
from bridge import *
import mapdl_text as apdl
import link_execute as m
def jobs():
    for g in ('G49','G53','G108'):
        x=bridge(g,True)
        if g=='G53':
            extra=load(INPUT/'complex'/(BR[g]['tag']+'.npz'))
            x['F']=np.vstack([x['F'][:2],extra['F'][[3,5]]])
            x['keys']=np.r_[x['keys'][:2],extra['keys'][[3,5]]]
            assert list(x['keys'][2:])==['dipole2','lower2']
        yield g,x,g.lower()+'h',None,None,'H'
        if g=='G49':
            for mid,mode in [(1743,'M'),(1743,'G'),(1742,'M')]:
                yield g,x,'d'+str(mid)+mode.lower(),np.array([mid-1]),np.array([.0001]),mode
        if g=='G53':
            _,_,I,w=list(patterns(x,g))[-1]
            yield g,x,'g53x',I,w*.10,'G'
        if g=='G108':
            yield g,x,'g108x',np.array([28]),np.array([.25]),'M'
def go(dest,raw,execute=False):
    assert_fresh(dest)
    m.OUT=raw
    cert=[];totals=[];deltas=[];observed=[]
    for g,x,job,I,d,mode in jobs():
        F=x['F'].copy();c=x['fixed'];f=x['free']
        Y,sy=exact(x,return_lu=True)
        b,bc,k,K,lu=sy
        E=x['E_Pa'].copy();A=x['area_m2'].copy()
        df=np.zeros_like(F)
        if mode=='G':
            A[I]*=1-d
            df[0]=source(x,I,d)
        elif mode=='M':E[I]*=1-d
        if mode=='H':total=Y;kd=k
        else:
            delta,total,ds=refactor_change(x,F,b,bc,k,Y,I,d,df);kd=ds[0]
        F+=df
        model=dict(xyz=x['xyz_m'],edges=x['connectivity'],node_ids=x['node_ids'],member_ids=x['member_ids'],
            mode='H',member=None,E=E,A=A,rho=np.full_like(E,7850.),fixed=c)
        lines=['FINISH','/CLEAR,NOSTART']+apdl._model(model,'00')
        for h,key in enumerate(x['keys']):lines+=apdl._static(model,f'{h+1:02}',[F[h]],False,job+'_'+key)
        deck=('\n'.join(lines+['/EXIT,NOSAVE',''])).encode('ascii')
        src=raw/job
        rec,log=m.launch(src,job,deck,execute)
        active=apdl._active(src,model,'00')
        nodes,bars,_,_=apdl._definitions(model)
        cons=[(nodes[i//3],int(i%3)+1) for i in c]
        if mode=='H':healthy=[]
        for j,key in enumerate(x['keys']):
            nt=f'{j+1:02}'
            def grab(q,indices,n):return apdl._table(src/(q+nt+'.txt'),indices,n)
            assert np.array_equal(np.loadtxt(src/f'index{nt}.txt'),[1,1,1])
            applied=grab('force',nodes,3).ravel()
            U=grab('u',nodes,3).ravel();R=grab('rf',cons,1).ravel()
            N,A0=grab('bar',bars,2).T
            assert np.isfinite(np.r_[U,N,A0,R,applied]).all() and max(abs(U[c]))<=1.e-12
            header=dict(g=g,job=job,key=key,mode=mode,members='' if I is None else ' '.join(map(str,I+1)),d='' if I is None else ' '.join(map(str,d)),
                 bars=len(bars),nodes=len(nodes),support=len(c))
            row=dict(**header,warnings=log.count('*** WARNING ***'),coord=active['coordinate_rel'],properties=active['max_property_rel'],
                 load_rel=relative(applied,F[j]),load_max_abs_N=abs(applied-F[j]).max(),constitutive=relative(kd*(b@U[f]),N))
            vals=U[f],N,A0,R
            if mode=='H':healthy.append(vals)
            else:q=dict(**header)
            for h,(name,v,l) in enumerate(zip(('u','recovered','native','R'),vals,(0,1,1,2))):
                y=total[l][j]
                row[name+'_rel']=relative(v,y,LIMIT[l]);row[name+'_max_abs']=abs(v-y).max()
                if mode!='H':
                    ref=delta[l][j];change=v-healthy[j][h]
                    q[name+'_norm']=norm(ref)
                    q[name+'_rel']=norm(change-ref)/norm(ref) if norm(ref)>0 else None
                    q[name+'_max_abs']=abs(change-ref).max()
                    q[name+'_active']=int(norm(ref)>max(1.e-9*norm(Y[l][j]),LIMIT[l]))
            totals.append(row)
            if mode!='H':
                deltas.append(q)
                if g=='G49' and j==0:
                    ix=np.flatnonzero(f==3*126+2).item()
                    observed.append(dict(**header,node=127,uz_um=1.e6*(U[f][ix]-healthy[j][0][ix]),ref_um=1.e6*delta[0][j,ix]))
            assert row['load_rel']<1e-9 and max(row[q+'_rel'] for q in ('u','native','recovered','R'))<1.e-6,row
        for src0 in sorted(src.iterdir()):
            if src0.suffix.lower() in ('.dat','.out','.txt','.json'):
                cert.append(dict(job=job,file=src0.name,hash=sha(src0)))
        print(job,'solved or replayed',len(F),'warnings',log.count('*** WARNING ***'),'seconds',round(rec['seconds'],2),flush=True)
    for name,z in [('total',totals),('delta',deltas),('node127',observed),('hashes',cert)]:
        table(dest/(name+'.csv'),z)
    provenance(dest/'environment.json',[__file__,Path(m.__file__),Path(apdl.__file__)])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--raw',type=Path,required=True);cli.add_argument('--execute',action='store_true')
    args=cli.parse_args();go(args.out,args.raw.resolve(),args.execute)

