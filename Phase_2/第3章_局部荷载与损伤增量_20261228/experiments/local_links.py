"""Independent LINK180 comparison of healthy and geometrically local changes.
Reuses the already inventoried G49 healthy output. New solves only with --execute.
"""
from linkcheck import *
from endpoint import modes

def run(out,raw,execute,existing):
    assert_fresh(out)
    m.OUT=raw
    g,x,base_job,*_=next(jobs())
    assert g=='G49' and base_job=='g49h'
    obj=modes(x);assert len(obj.bars)==56
    ids=x['member_ids'][obj.bars];f=x['free'];c=x['fixed']
    F=x['F'];Y,sy=exact(x,F,True)
    inv=[];tests=[];summary=[]
    for job,i0 in [('g49h',0),('local4m',4),('local6m',6),('local56m',-1)]:
        E=x['E_Pa'].copy()
        use=np.ones(len(ids),bool) if i0==-1 else ids==i0
        D=use*.1
        N,du,J=obj.fixed(F,D);du=obj.assemble(du,len(x['xyz_m']))
        assert (D>0).sum() in (0,1,56)
        E[obj.bars]*=1.-D
        healthy=i0==0
        if healthy:
            src=existing/job;ref=Y
        else:
            src=raw/job
            delta,ref,ds=refactor_change(x,F,*sy[:3],Y,obj.bars[use],D[use])
            assert abs(du[:,f]-delta[0]).max()<1.e-12
        model=dict(xyz=x['xyz_m'],edges=x['connectivity'],node_ids=x['node_ids'],member_ids=x['member_ids'],
                   mode='H',member=None,E=E,A=x['area_m2'],rho=np.full_like(E,7850.),fixed=c)
        lines=['FINISH','/CLEAR,NOSTART']+apdl._model(model,'00')
        for h,key in enumerate(x['keys']):lines+=apdl._static(model,f'{h+1:02}',[F[h]],False,job+'_'+key)
        deck=('\n'.join(lines+['/EXIT,NOSAVE',''])).encode('ascii')
        rec,log=m.launch(src,job,deck,execute and not healthy)
        active=apdl._active(src,model,'00')
        nodes,bars,_,_=apdl._definitions(model)
        cons=[(nodes[i//3],int(i%3)+1) for i in c]
        if healthy:before=[]
        else:
            for file in sorted(src.iterdir()):
                if file.suffix.lower() in ('.dat','.out','.txt','.json'):
                    inv.append(dict(job=job,file=file.name,hash=sha(file)))
        for j,key in enumerate(x['keys']):
            nt=f'{j+1:02}'
            def grab(q,idx,n):return apdl._table(src/(q+nt+'.txt'),idx,n)
            assert np.array_equal(np.loadtxt(src/f'index{nt}.txt'),[1,1,1])
            applied=grab('force',nodes,3).ravel();U=grab('u',nodes,3).ravel()
            R=grab('rf',cons,1).ravel()
            restored,native=grab('bar',bars,2).T
            assert np.isfinite(np.r_[U,restored,native,R,applied]).all() and max(abs(U[c]))<=1.e-12
            row=dict(job=job,load=key,members=' '.join(map(str,ids[use])),d=0.1 if i0 else 0,
                     load_rel=relative(applied,F[j]),coord=active['coordinate_rel'],properties=active['max_property_rel'],
                     warnings=log.count('*** WARNING ***'))
            vals=[U[f],restored,native,R]
            for col,v,r in zip(('u','recovered','native','R'),vals,(0,1,1,2)):row[col+'_rel']=relative(v,ref[r][j],LIMIT[r])
            assert row['load_rel']<1.e-9 and max(row[q+'_rel'] for q in ('u','native','recovered','R'))<1.e-6,row
            summary.append(row)
            if healthy:
                before.append(vals);continue
            dif=[q-p for q,p in zip(vals,before[j])]
            locs=np.isin(f//3,obj.nodes[use])
            ix=np.flatnonzero(use)[0];node=obj.nodes[ix];it=np.nonzero(f//3==node)[0]
            r=dict(job=job,key=key,node=int(x['node_ids'][node]),bars=int(use.sum()),
                   max_du_m=abs(du[j]).max(),local_err_m=abs(dif[0][locs]-du[j,f][locs]).max(),
                   remote_m=abs(dif[0][~locs]).max(),native_N=abs(dif[2]).max(),
                   recovered_N=abs(dif[1]).max(),R_N=abs(dif[3]).max())
            for b in it:
                axis='XYZ'[f[b]%3]
                r[axis+'_um']=dif[0][b]*1.e6;r[axis+'_formula_um']=du[j,f[b]]*1.e6
            tests.append(r)
        print(job,len(F),log.count('*** WARNING ***'),rec['seconds'],flush=True)
    for key,q in [('total',summary),('delta',tests),('hashes',inv)]:table(out/(key+'.csv'),q)
    provenance(out/'environment.json',[__file__,Path(m.__file__),Path(apdl.__file__),ENGINE/'endpoint.py'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--raw',required=True,type=Path)
    p.add_argument('--existing',type=Path,default=INPUT/'mapdl');p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    run(a.out,a.raw.resolve(),a.execute,a.existing.resolve())

