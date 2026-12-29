"""Reassemble the three historical MST samples from their issued decks.
Dense element-by-element check, independent of the study's sparse operator.
The combination rows in the references were formed from the four basic cases.
No new engineering project or external software call is made.
"""
from inverse import Path,argparse,np,check,read,save,hashlib,csv_in,json
from average_frames import write
D=Path(__file__).resolve().parents[1]
samples=D/'software_cases/mst'
hand=D/'handoff'
cases=['SW','G_roof','Q1','W1','C1','C2','C3','C4']
coefs=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],
    [1,1,0,0],[1.2,1.2,1.4,0],[1,1,.5,1.4],[1,1,1,0]])
zdir=np.array([1,1,-1])
def selected(table,tag,key='model'):
    return [row for row in table if row[key]==tag]
def rows_for(data,tag,kind):
    rows=selected(data,tag,'case_id')
    return sorted(rows,key=lambda x:int(x[kind]))
def values(rows,keys):
    a=np.array([[float(v[k]) for k in keys] for v in rows])
    check(np.isfinite(a).all(),'nonfinite reference')
    return a
def run_one(folder):
    name=folder.name
    lines=(folder/'input.log').read_text(encoding='ascii').splitlines()
    def section(tag):
        i=lines.index('/'+tag+'/')+1
        return np.array([list(map(float,t.split())) for t in lines[i:lines.index('##',i)] if len(t.split())>1])
    X=section('NODECORD2')
    bars=section('MAST_ELEMS_6')
    secs=section('SECTION PROPERTIES')
    supports=section('SUPPORT INFORMATION').astype(int)
    for data,col in [(X,0),(bars,0),(secs,1)]:
        check(np.array_equal(data[:,col],np.arange(1,len(data)+1)),'ID sequence')
    n,m=len(X),len(bars)
    xyz=X[:,1:4]*zdir
    locked=np.zeros((n,3),bool)
    locked[supports[:,0]-1]=supports[:,1:4].astype(bool)
    free=np.flatnonzero(~locked.reshape(-1))
    stations=selected(csv_in(hand/'mst_stations.csv'),name)
    members=selected(csv_in(hand/'mst_members.csv'),name)
    labels=selected(csv_in(hand/'mst_loads.csv'),name)
    check([int(q['node1']) for q in stations]==list(range(1,n+1)),'station IDs')
    check(np.allclose(xyz,values(stations,['x_m','y_m','z_up_m']),rtol=0,atol=1e-12),'positions')
    for lock,row in zip(locked,stations):
        check(row['fixed_xyz']==''.join(str(int(b)) for b in lock) and
            row['available']==''.join(a for a,k in zip('XYZ',lock) if not k),'station axes')
    check([int(q['member1']) for q in members]==list(range(1,m+1)),'member IDs')
    check([q['case'] for q in labels]==cases,'load names')
    K=np.zeros((3*n,3*n))
    basis=np.zeros((n,3,4))
    elem=[]
    for row,target in zip(bars,members):
        a,b=np.asarray(row[2:4],int)-1
        check([a+1,b+1]==[int(target[k]) for k in ['nodeA1','nodeB1']],'connectivity')
        Dmm,tmm=secs[int(row[-1])-1,2:4]
        area=np.pi/4*(Dmm**2-(Dmm-2*tmm)**2)/1e6
        delta=xyz[b]-xyz[a]
        length=np.linalg.norm(delta)
        check(abs(length-float(target['L_m']))<1e-11 and abs(area-float(target['area_m2']))<1e-13,'section or length')
        row6=np.r_[-delta,delta]/length
        idx=np.r_[3*a:3*a+3,3*b:3*b+3]
        k=206e9*area/length
        K[np.ix_(idx,idx)]+=k*np.outer(row6,row6)
        elem.append((idx,k*row6))
        # The three sample decks use 12.74 N/kg for their effective weight.
        basis[[a,b],2,0]-=area*length*7850*12.74/2
    for k,t in enumerate(['DEADLOAD','LIVELOAD1','WINDLOAD1'],1):
        for row in section(t):basis[int(row[0])-1,:,k]+=row[1:4]*1000*zdir
    loads=basis.reshape(3*n,4)@coefs.T
    u=np.zeros_like(loads)
    u[free]=np.linalg.solve(K[np.ix_(free,free)],loads[free])
    force=np.array([ke@u[ids] for ids,ke in elem])
    residual=K@u-loads
    check(np.max(abs(residual[free]))<1e-6,'equilibrium error')
    check(np.allclose(u[2::3,6]*1e3,values(stations,['C3_up_mm'])[:,0],atol=1e-9,rtol=0),'C3 displacement')
    check(np.allclose(force[:,6],values(members,['C3_axial_N'])[:,0],atol=1e-6,rtol=0),'C3 force')
    dis,ax,reac=[csv_in(folder/f) for f in ['displacements.csv','member_forces.csv','support_reactions.csv']]
    support1=sorted(supports[:,0])
    results=[]
    for i,h in enumerate(cases):
        us=rows_for(dis,h,'node_id')
        ns=rows_for(ax,h,'element_id')
        rs=rows_for(reac,h,'node_id')
        check([int(q['node_id']) for q in us]==list(range(1,n+1)),'displacement order')
        check([int(q['element_id']) for q in ns]==list(range(1,m+1)),'force order')
        check([int(q['node_id']) for q in rs]==support1,'reaction order')
        check(all(t['source']==labels[i]['source'] for t in us+ns+rs),'reference mapping')
        uref=values(us,['ux_mm','uy_mm','uz_mm'])*zdir
        nref=values(ns,['axial_kN_tension_positive'])[:,0]
        rref=values(rs,['rx_kN','ry_kN','rz_kN'])*zdir
        comp=residual[:,i].reshape(n,3)[np.array(support1)-1]*.001
        errs=[float(np.max(np.abs(y))) for y in [u[:,i]*1e3-uref.ravel(),force[:,i]*.001-nref,comp-rref]]
        check(np.allclose(errs[:2],[float(labels[i][k]) for k in ('max_U_mm','max_N_kN')],rtol=0,atol=1e-9),'historical errors')
        results.append(dict(model=name,case=h,source=labels[i]['source'],support_nodes=len(rs),
              max_U_mm=errs[0],max_N_kN=errs[1],max_R_kN=errs[2],free_residual_N=float(np.max(abs(residual[free,i])))))
    return n,m,results
def main(dest):
    dest.mkdir(parents=True,exist_ok=False)
    receipts=read(samples/'source_files.json')
    check(len(receipts)==12,'sample file count')
    for name,h in receipts.items():
        path=(samples/name).resolve()
        check(samples in path.parents and hashlib.sha256(path.read_bytes()).hexdigest()==h,'sample file changed')
    nodes=bars=0
    checks=[]
    for name in ['01_gable_grid','02_l_saddle','03_box_truss']:
        n,m,meeting=run_one(samples/name)
        nodes+=n;bars+=m;checks.extend(meeting)
    o=dict(models=3,nodes=nodes,members=bars,states=len(checks),base_cases=12,linear_combinations=12,
        reaction_vectors=sum(q['support_nodes'] for q in checks))
    for f in ['max_U_mm','max_N_kN','max_R_kN','free_residual_N']:o[f]=max(q[f] for q in checks)
    check([nodes,bars,len(checks)]==[97,291,24],'scope')
    check(o['max_U_mm']<1e-4 and o['max_N_kN']<1e-3,'historical displacement or axial error')
    write(checks,dest/'by_case.csv')
    save(dest/'summary.json',o)
    print(json.dumps(o,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,required=True)
    main(p.parse_args().dest)

