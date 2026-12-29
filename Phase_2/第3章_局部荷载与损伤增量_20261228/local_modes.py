"""Single-node modes under fixed loads. Does NOT test arbitrary changes.
Input is a stable truss supplied in the chapter's JSON schema.
Use --verify for an independent structural stability and equilibrium check.
"""
from pathlib import Path
import sys,argparse
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'solver'))
from model_io import parse,require
from core import table,dump,exact,np
from endpoint import modes
from reanalysis import refactor_change

def run(path,out,d,member=None,check=False,strict=False):
    require(0<d<1-1.e-8 and not out.exists(),'Supply 0 < d < 1-1e-8 and a fresh output folder')
    c=parse(path);x=c.x
    F=c.C@x['F']
    obj=modes(x,strict)
    bars=c.ids['member_ids'][obj.bars];nodes=c.ids['node_ids'][obj.nodes]
    sel=(bars==member) if member is not None else np.ones(len(bars),dtype=bool)
    if member is not None:require(sel.any(),'Single-node criterion not met. Use solver/query.py to solve the change.')
    v=obj.bars[sel]
    N,du,J=obj.fixed(F,sel*d)
    total=obj.assemble(du,len(x['xyz_m']))
    info=dict(model=path.name,assumption='仅适用于已确认稳定的线弹性铰接杆系、固定外力 M。零位移指该状态的变化量为零。',
               number_of_applied_changes=len(v),load_count=len(F),eligible=len(bars),drop=float(d),
               criterion='both' if strict else 'geometry',
               direction_rounding_differences=[int(t) for t in c.ids['member_ids'][obj.geometry_only]],
               numerical_only=[int(t) for t in c.ids['member_ids'][obj.direction_only]],
               reassembled=bool(check))
    records=[];rows=[]
    for j,(i,n) in enumerate(zip(bars,nodes)):
        item=dict(member=int(i),node=int(n),hX=obj.h[j,0],hY=obj.h[j,1],hZ=obj.h[j,2],
                  k_N_m=obj.k[j],also_normalized_rank=int(obj.both[j]),applied=int(sel[j]))
        records.append(item)
        if not sel[j]:continue
        for a,k in enumerate(c.names):
            r=dict(load=k,member=int(i),node=int(n),N0_N=N[a,j],drop=d,delta_N_N=0.,
                   reaction_change_N=0.)
            for m,b in enumerate('XYZ'):
                r['du'+b+'_um']=du[a,j,m]*1.e6
                r['deriv'+b+'_um']=J[a,j,m]*1.e6
            rows.append(r)
    checks=[]
    if check:
        y,t=exact(x,F,True)
        info['checked_positive_pivots']=True
        if len(v):
            delta=refactor_change(x,F,*t[:3],y,v,np.full(len(v),d))[0]
            for j,key in enumerate(c.names):
                checks.append(dict(load=key,max_N0_N=np.max(abs(y[1][j,v]-N[j,sel])),
                                   max_error_du_m=np.max(abs(delta[0][j]-total[j,x['free']])),
                                   max_error_dN_N=np.max(abs(delta[1][j])),max_error_dR_N=np.max(abs(delta[2][j]))))
    out.mkdir(parents=True)
    dump(out/'description.json',info)
    table(out/'modes.csv',records,keys='member node hX hY hZ k_N_m also_normalized_rank applied'.split())
    if rows:
        table(out/'increments.csv',rows)
        np.savez_compressed(out/'increment_SI.npz',loads=np.asarray(c.names),node_ids=c.ids['node_ids'],du=total,
            free=x['free'],fixed=x['fixed'],selected_members=bars[sel],mode_nodes=nodes[sel],
            dN=np.zeros((len(F),len(c.ids['member_ids']))),dR=np.zeros((len(F),len(x['fixed']))))
    if checks:table(out/'checks.csv',checks)
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--drop',type=float,required=True)
    p.add_argument('--member',type=int,help='If omitted, apply the reduction simultaneously to all qualifying members')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--strict',action='store_true',help='Require exact rank property using geometry and also rounded components')
    a=p.parse_args()
    r=run(a.model,a.out,a.drop,a.member,a.verify,a.strict)
    print('Eligible',r['eligible'],'Applied',r['number_of_applied_changes'],'Checked',r['reassembled'])

