"""Untrained nested Ritz space. Standalone with the adjacent portable module set or stage_4_followup."""
import sys, argparse
from pathlib import Path
R=Path(__file__).resolve().parent
if not (R/'core.py').is_file():sys.path.insert(0,str(R.parents[1]/'stage_4_followup'))
from forward import *
from physical import trial
import scipy.linalg as la
def expand(V,Z,tol=1e-10):
    Q,L=np.linalg.qr(V,mode='reduced')
    require(np.min(np.abs(np.diag(L)))>1.e-12*norm(L),'Singular 54-column space')
    H=Z-Q@(Q.T@Z);H-=Q@(Q.T@H)
    A,s,_=np.linalg.svd(H,full_matrices=False)
    m=int(sum(s>tol*s[0]))
    return np.c_[Q,A[:,:m]],s
def build(x,sys0):
    # All 70 columns are built in one pass. No network is loaded.
    mat,_,_=trial(x,sys0,'Learned')
    return expand(mat[:,:54]+mat[:,54:108],mat[:,108:])
def prepare_aug(x):
    bf,bc,k,K=sys0=system(x)
    Q,s=build(x,sys0)
    H=Q.T@(K@Q)
    L=la.cho_factor((H+H.T)*.5,check_finite=True)
    def solve_all(F):
        U=Q@la.cho_solve(L,Q.T@F[:,x['free']].T)
        return from_u(x,F,U.T,bf,bc,k)
    return solve_all,Q.shape[1]
def export_augmented(path,out):
    case=parse(path);x=case.x
    require(not case.state,'Use intact or explicitly reassembled inputs')
    require('TOPOLOGY' not in coverage(x),'Needs a labelled, double-layer grid with upper and lower chords and webs')
    # Always cross-check the exported example. This cost is additional to isolated method timings.
    ref=exact(case.actual())
    solve_all,rank=prepare_aug(x)
    Y=combine(case.C,solve_all(x['F']))
    a=audit_response(case,Y,'aug')
    d=numeric(ref,Y)
    a['cases'].update({'error_'+q:d[q] for q in ('u','N','R','E','joint','u_r2','N_r2','R_r2')})
    a['cases']['B_kN']=np.array([pressure(v,w)[2][0] for v,w in zip(ref[1],Y[1])])
    result=export(Path(out),case,(Y,None,a,{},ref),'aug',0,path)
    result['rank']=rank;result['augmented']=True;result['trained_parameters']=0
    dump(Path(out)/'summary.json',result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Evaluate the nested projection and independently reassemble the sparse FE model')
    p.add_argument('input',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(export_augmented(a.input,a.out))
