"""An additional review list from disagreement in predicted envelope combinations.
This script has no reference-response input or FE calls. It never clears FE_REVIEW.
"""
from augmented import *
from physical import ritz
def disagreements(predictions):
    shapes={v.shape for v in predictions}
    require(len(predictions)>=2 and len(shapes)==1,'Match at least two predictions')
    require(all(np.isfinite(v).all() for v in predictions),'Non-finite force prediction')
    result={}
    for sig,s in [(1,'T'),(-1,'C')]:
        any_positive=np.zeros(predictions[0].shape[1],dtype=bool)
        common=np.ones_like(predictions[0],dtype=bool)
        for v in predictions:
            z=sig*v
            peak=z.max(0);any_positive |= (peak>0)
            tol=np.maximum(1.e-6,1.e-8*np.abs(peak))
            common &= (peak>0)&(z>=peak-tol)
        result[s]=any_positive&(~common.any(0))
    result['both']=result['T']|result['C']
    return result
def from_basic(case):
    x=case.x;f=x['free'];F=x['F']
    require(not case.state and 'TOPOLOGY' not in coverage(x),'Supply a double-layer grid in the assembled state')
    bf,bc,k,K=sys0=system(x)
    mat,_,_=trial(x,sys0,'Learned')
    Q,_=expand(mat[:,:54]+mat[:,54:108],mat[:,108:])
    H=Q.T@(K@Q);H=.5*(H+H.T);C=Q.T@F[:,f].T
    def calc(rank):
        L=la.cho_factor(H[:rank,:rank],check_finite=True)
        U=Q[:,:rank]@la.cho_solve(L,C[:rank])
        return combine(case.C,from_u(x,F,U.T,bf,bc,k))
    return calc(54),calc(Q.shape[1])
def print_list(case,out):
    require(not out.exists(),'Choose a new output CSV')
    V,A=from_basic(case);flags=disagreements([V[1],A[1]])
    alist=audit_response(case,A,'aug')['priority'];priority=alist|flags['both']
    def pick(Y,s,j):
        v=s*Y[1][:,j]
        return case.names[v.argmax()] if v.max()>0 else ''
    rows=[[i,pick(V,1,j),pick(A,1,j),pick(V,-1,j),pick(A,-1,j),
           *map(int,[flags['T'][j],flags['C'][j],alist[j],priority[j]]),'FE_REVIEW'] for j,i in enumerate(case.ids['member_ids'])]
    out.parent.mkdir(parents=True,exist_ok=True)
    array_csv(out,['member','T_V64','T_Aug','C_V64','C_Aug','T_disagree','C_disagree','original','combined','flag'],rows)
    print(len(alist),'bars',int(alist.sum()),'original',int(priority.sum()),'combined; check every load case using FE.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Mark V64 and augmented-space combination disagreements. Ranking tool only.')
    p.add_argument('input',type=Path)
    p.add_argument('--csv',type=Path,required=True)
    a=p.parse_args()
    print_list(parse(a.input),a.csv)
