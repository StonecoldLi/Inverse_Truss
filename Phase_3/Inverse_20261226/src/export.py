"""Export explicit SI geometry, station roster, acquisition masks and independent loads."""
from samples import *
from plans import families
from average_frames import average,reading_count
def export(g,family):
    M=model(g);m=nominal(M)
    s=Structure(m);D=OUT/f'handoff/models/G{g}';D.mkdir(parents=True,exist_ok=True)
    dump(D/'model.json',m)
    assert np.allclose(s.rho,M.rho,rtol=0,atol=1.e-9)
    assert np.array_equal(M.free,s.free)
    nodes=M.free[M.z]//3+1
    assert len(set(nodes))==len(nodes)
    rank={k:j+1 for j,k in enumerate(nodes)}
    rankp={};rankj={}
    if family=='cyl':
        layout=readj(OUT/f'models/layout{g}.json')
        rankp={nodes[k]:j+1 for j,k in enumerate(layout['orderP'])}
        rankj={nodes[k]:j+1 for j,k in enumerate(layout['orderJ'])}
    freeid={j:i for i,j in enumerate(M.free)}
    tab(D/'stations.csv',(dict(node1=i+1,X_m=x,Y_m=y,Z_m=z,rank_R=rank.get(i+1,''),rank_P_opt=rankp.get(i+1,''),rank_J=rankj.get(i+1,''),
        **{h+'_free_row0':freeid.get(i*3+a,'') for a,h in enumerate('XYZ')}) for i,(x,y,z) in enumerate(M.x)))
    tab(D/'members.csv',(dict(member1=i+1,start1=u+1,end1=v+1,role=M.role[i],group=M.group[i],length_m=M.L[i],E_Pa=M.E[i],A_m2=M.A[i],EA_N=m['EA_N'][i],
        rho=M.rho[i],**{str(name)+'_N':M.N[i,j] for j,name in enumerate(M.load)},**{str(name)+'_MPa':M.N[i,j]/M.A[i]/1.e6 for j,name in enumerate(M.load[:2])}) for i,(u,v) in enumerate(M.c)))
    tab(D/'nominal_response.csv',(dict(free_row0=i,dof0=k,node1=k//3+1,axis='XYZ'[k%3],**{str(l)+'_um':M.U[i,j]*1.e6 for j,l in enumerate(M.load)}) for i,k in enumerate(M.free)))
    v=validation(M);test=OUT/f'handoff/validation_only/G{g}';test.mkdir(exist_ok=True,parents=True)
    dump(test/'loads.json',dict(units='N',positive_Z='up',free_dof0=M.free,labels=['half','oblique','point'],forces_N=v.F,nominal_critical1=[(j+1).tolist() for j in v.S],residual_ratio=v.residual))
    arms=[('XYZ35','policy' if g<100 else 'policyT','B')]
    if family=='cyl':
        arms+=[('P_opt','confirm','P_opt'),('J','confirm','J'),('JG','confirm','JG'),('Z85_3x','raw_frames','equal'),('XYZ100_3loads','more','TYplus100')]
    else:
        for a in readt(OUT/'tables/first_supported.csv'):
            if a['family']==family and a['status']=='supported':arms.append((a['config'],a['batch'],a['config']))
    configs={};metadata=[]
    for label,run,k in arms:
        r=OUT/'runs'/run;spec=readj(r/'start.json')['plan']['spec'][k];c=config(M,spec)
        rec=readj(r/f'channel/{k}_{g}.json')['mask'];cuts=readj(r/'cuts.json')
        repeats=3 if label=='Z85_3x' else 1
        sig=1.25*math.sqrt(1./repeats)
        rows=[]
        for l in c.ld:
            for j in c.rows:
                idx=M.free[j]
                rows.append(dict(load=M.load[l],kind='node',id1=idx//3+1,axis='XYZ'[idx%3],unit='um',sd_frame=sig,healthy='',current='',n_healthy=repeats,n_current=repeats))
            for j in c.me:rows.append(dict(load=M.load[l],kind='strain',id1=j+1,axis='axial',unit='ue',sd_frame=1.,healthy='',current='',n_healthy=1,n_current=1))
        assert len(rows)==len({(q['load'],q['kind'],q['id1'],q['axis']) for q in rows})
        assert reading_count(rows)==rec['raw_cost'] and c.p==rec['station_count']
        assert [t['id1'] for t in rows if t['load']==M.load[0] and t['kind']=='node']==rec['nodes1']
        if label=='XYZ35':folder=D
        else:folder=D/'masks'/label;folder.mkdir(exist_ok=True,parents=True)
        tab(folder/'readings_template.csv',rows);hh=fingerprint(m,readt(folder/'readings_template.csv'))
        cal=dict(fingerprint=hh,alarm=cuts[k+'_960']['tau'],strict=cuts[k+'_995']['tau'],n=cuts[k+'_960']['n'],scope=run+' / '+k+' ; simulated structure mixture only')
        dump(folder/'calibration.json',cal)
        if repeats>1:
            raw=[dict(load=q['load'],kind=q['kind'],id1=q['id1'],axis=q['axis'],unit=q['unit'],sd_frame=1.25,state=st,rep=h,value='') for q in rows for st in ('healthy','current') for h in range(1,4)]
            assert fingerprint(m,average([dict(t,value=0.) for t in raw]))==hh
            tab(folder/'raw_template.csv',raw)
        configs[label]=dict(source_batch=run,source_config=k,relative_path=folder.relative_to(D).as_posix(),mask=rec)
        metadata.append(dict(g=g,family=family,design=label,scenario=run,arm=k,stations=c.p,eligible=len(M.z),raw=reading_count(rows),nominal_loads=' '.join(M.load[c.ld]),threshold=cal['alarm'],strict_threshold=cal['strict'],fingerprint=hh,folder=folder.relative_to(OUT/'handoff').as_posix()))
    dump(D/'layout.json',configs)
    if g in [25,100]:
        for case,label in ([('grid','XYZ35'),('repeat','Z85_3x'),('hybrid','JG')] if g==25 else [('truss','XYZ35')]):
            assert readj(OUT/f'toolkit/{case}/calibration.json')['fingerprint']==next(t['fingerprint'] for t in metadata if t['design']==label)
    index=dict(g=g,family=family,nodes=len(M.x),members=len(M.c),free_rows=len(M.free),eligible=len(M.z),loads=len(M.load),designs=len(metadata),path=D.relative_to(OUT/'handoff').as_posix(),model_sha256=sha(D/'model.json'),loads_sha256=sha(test/'loads.json'))
    return index,metadata
if __name__=='__main__':
    I=[];A=[]
    for f,gs in families.items():
        for g in gs:
            i,a=export(g,f);I.append(i);A.extend(a);print(g,len(a),flush=True)
    tab(OUT/'handoff/index.csv',I);tab(OUT/'handoff/designs.csv',A)
    names=readt(OUT/'tables/design.csv')
    tab(OUT/'tables/design_named.csv',({'selected_load0' if k=='j' else k:v for k,v in i.items()} for i in names))
    print(len(I),len(A),'members',sum(x['members'] for x in I))
