"""Predict displacements and axial forces for an independent load file.
Reads only geometry, member properties, restraints and specified force vectors.
"""
import argparse,csv
from inverse import *
def calculate(model,loads,dest):
    s=Structure(model)
    labels=loads['labels'];F=np.asarray(loads['forces_N'],float)
    check(loads['units']=='N' and loads['positive_Z']=='up','load convention')
    check(np.array_equal(loads['free_dof0'],s.free),'load row index mismatch')
    check(len(labels)>0 and len(set(labels))==len(labels) and F.shape==(len(s.free),len(labels)) and np.isfinite(F).all(),'load dimensions or duplicate labels')
    U,N=s.response(F)
    check(np.max(np.abs(s.B.T@N-F))<1e-7*max(1,np.abs(F).max()),'equilibrium failure')
    dest.mkdir(parents=True,exist_ok=False)
    for name,key,rows,v in [('displacements_um','free_dof0',s.free,U*1.e6),('forces_N','member1',np.arange(len(s.c))+1,N)]:
        with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as h:
            w=csv.writer(h);w.writerow([key,*labels])
            for j,value in zip(rows,v):w.writerow([j,*value])
    return U,N
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('loads',type=Path)
    p.add_argument('--dest',required=True,type=Path);a=p.parse_args()
    calculate(read(a.model),read(a.loads),a.dest);print('Saved',a.dest)

