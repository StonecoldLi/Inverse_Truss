"""Where would a given member produce a larger calculated response?
Uses only the upper_chord role and structural inputs. Fixed-force single-member M.
No input measurement or diagnosis. Force is a theoretical 1 kN, not a site prescription.
"""
from pathlib import Path
import sys,argparse
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'solver'))
from model_io import parse,require,simple
from core import np,norm,table,dump,jread,system,factor,exact
from bounded import prepare
from stations import top,mkrows,columns,dipoles,pick,value,uniform_cap
from reanalysis import refactor_change
def run(case,who,d,stations,method,step,check,out):
    require(0<d<1.-1e-8 and not out.exists(),'Supply 0<d<1-1e-8 and a new output directory')
    x=case.x;ids=case.ids['node_ids']
    bar=np.flatnonzero(case.ids['member_ids']==who)
    require(len(bar)==1,'Supply original member number')
    pos,node=top(x)
    ix={(int(ids[m//3]),'XYZ'[m%3]):i for i,m in enumerate(x['free'])}
    channels=[tuple(q) for q in stations]
    require(len(channels)==len(set(channels)) and len(channels)>0 and
            all(len(q)==2 and simple(q[0]) and q in ix for q in channels),'Need unique, free observations')
    obs=np.array([ix[q] for q in channels])
    meta=dict(member=who,drop=d,method=method,steps=step if method!='fe' else None,
        mode='M',vertical_total_N=-1000.,positions=len(pos),channels=len(obs),
        note='仅既定单杆、固定外力、上弦竖向可动节点。所用理论节点力替换文件中的全部原荷载。')
    if method=='fe':
        B,C,k,K=system(x);lu=factor(K);A=dipoles(B,k,bar)
        V=lu.solve(A.T.toarray())
        p=V[pos].T;z=V[obs].T;r=(A@V).diagonal()
        require(0-1.e-8<=r[0]<=1+1.e-8,'Recheck stiffness, restraint and independence')
        i=abs(p).argmax(axis=1);bound=None
    else:
        cfg=jread(P/'results/bounded/bounded.json')
        op,log=prepare(x,cfg['cut'],verify=True)
        _,p,z,r,b=next(columns(op,cfg,mkrows(op),bar,pos,obs,(step,)))
        i,u,c=pick(p,b[0])
        bound=float(uniform_cap(p,z,b,d)[0])*1.e6
        meta.update(spectral_test=log,rho_error_limit=float(b[2][0]),component_limit_um=bound,
             nonzero_response=bool(abs(z[0]).max()>b[1][0] and abs(p[0]).max()>b[0][0]),
             unique=bool(u[0] and abs(z[0]).max()>b[1][0]),
             at_least_99pct=bool(c[0] and abs(z[0]).max()>b[1][0]),
             condition='按精确算术及谱下限假定。选点判断同时要求确认测点向量非零，不表示信号大于噪声。')
    du=value(p,z,r,i,d)[0];avg=value(p,z,r,None,d)[0]
    a=abs(p[0]);g=1000.*d/(1.-d*float(np.clip(r[0],0,1)))*1e6
    rows=[]
    for j in np.argsort(-a,kind='stable'):
        rows.append(dict(load_node=int(ids[node[j]]),Fz_N=-1000.,norm_um=a[j]*g*norm(z),
            max_component_um=a[j]*g*abs(z).max(),picked=int(j==i[0]),error_bound_um=bound))
    data=[dict(node=n,axis=k,point_um=du[l]*1e6,uniform_um=avg[l]*1e6) for l,(n,k) in enumerate(channels)]
    meta.update(chosen=int(ids[node[i[0]]]),projected_rho=float(np.clip(r[0],0,1)),
                point_norm_um=norm(du)*1e6,uniform_norm_um=norm(avg)*1e6)
    if check:
        F=np.zeros((2,x['xyz_m'].size));f=x['free']
        F[0,f[pos[i[0]]]]=-1000.;F[1,f[pos]]=-1000./len(pos)
        y,sy=exact(x,F,True)
        D=refactor_change(x,F,*sy[:3],y,bar,[d])[0][0][:,obs]
        for l,row in enumerate(data):
            row.update(point_FE_um=D[0,l]*1e6,uniform_FE_um=D[1,l]*1e6)
        meta.update(max_error_um=abs(D-np.vstack([du,avg])).max()*1e6)
        if bound is not None:meta['within_numeric_bound']=bool(meta['max_error_um']<=bound)
    out.mkdir(parents=True)
    table(out/'vertical.csv',rows);table(out/'increments.csv',data);dump(out/'summary.json',meta)
    return meta
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',type=Path);cli.add_argument('--member',type=int,required=True);cli.add_argument('--drop',type=float,required=True)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--method',choices=['fe','band'],default='fe')
    cli.add_argument('--steps',choices=[1,2,4],type=int,default=2);cli.add_argument('--verify',action='store_true')
    cli.add_argument('--request',required=True,type=Path,help="JSON with observations as in recurrent.py")
    a=cli.parse_args()
    info=run(parse(a.model),a.member,a.drop,jread(a.request)['observations'],a.method,a.steps,a.verify,a.out)
    print('Selected node',info['chosen'],'Predicted signal in um',info['point_norm_um'])

