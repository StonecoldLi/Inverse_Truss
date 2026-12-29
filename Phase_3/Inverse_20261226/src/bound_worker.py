"""Score and conservative log-odds worker. No test labels, thresholds or held forces."""
from invert import *
from scipy.special import expit
def process(sol,Y,check):
    b=tt(Y)@sol.T.T
    logs,m=sol.logs(b)
    z,ix=torch.topk(logs,4,sorted=True)
    z=npy(z);idx=npy(ix);top=idx[:,0];u=idx[:,:3]
    score=logsumexp(z[:,:3],axis=1)
    cut=z[:,:3]-z[:,1:]>1.e-12
    length=(cut*np.arange(1,4)).max(1)
    pre=np.where(np.arange(3)<length[:,None],u+1,0)
    d=ix[:,0]
    j=torch.arange(len(Y),device=dev)
    c=npy(m[j,d]);r=npy(sol.r);s=npy(sol.s)
    lead=np.where(cut[:,0]&(s[top]>0),top+1,0)
    dhat=np.where(lead>0,c/(1+r[top]*c),0.)
    la=torch.log((1.-.25*sol.r)/(1.-.1*sol.r))
    own=npy(logs[j,d]+la[d]);alt=logs-la
    alt[j,d]=-torch.inf
    rest=npy(torch.logsumexp(alt,1))
    diag=[]
    if check:
        for i in range(min(2,len(Y))):
            bl=npy(b[i])
            lc=evidence('C',s,bl,r,order=24,return_moments=False)[0]+npy(sol.lw)
            lb=evidence('B',s,bl,r,return_moments=False)[0]+npy(sol.lw)
            j0=top[i];w=npy(la)
            for q in [.01,.001]:
                logh=np.log1p(-q)-np.log(q)
                oracle=lc[j0]-np.logaddexp(logh,logsumexp(np.delete(lc,j0)))
                lo=own[i]-np.logaddexp(logh,rest[i])
                lo_cpu=lb[j0]+w[j0]-np.logaddexp(logh,logsumexp(np.delete(lb-w,j0)))
                assert abs(lo-lo_cpu)<1.e-6 and lo<oracle+1.e-6,(lo,lo_cpu,oracle)
                diag.append(dict(i=i,prior=q,rod=j0+1,lower=expit(lo),actual=expit(oracle),odds_lower=lo,exact_quadrature=oracle,err=abs(lo-lo_cpu)))
    return dict(score=score,pre=pre.astype(np.int32),lead=lead.astype(np.int32),dhat=dhat,own=own,rest=rest),diag
def run(pc):
    try:
        while True:
            cmd,body=pc.recv()
            if cmd=='exit':return
            if cmd=='new':
                a=Solver(*body);pc.send('ok')
            if cmd=='block':pc.send(process(a,*body))
    except Exception:
        import traceback
        pc.send(('error',traceback.format_exc()))
    finally:pc.close()

