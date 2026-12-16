"""Independent single-member FD and PyTorch automatic differentiation of the stored neural operator."""
from allbars import *
def ad_network(x,j,d,mech):
    import torch
    torch.set_num_threads(1)
    tt=lambda a:torch.as_tensor(a,dtype=torch.float64)
    k=state(x,"H");kp=k*0;kp[j]=-k[j];g=graph(x,k);g1=graph(x,k+kp)
    F=x[HD+"_F"].ravel();Fp=F*0
    if mech=="G":Fp[3*x["connectivity"][j]+2]=x["H__mass"][j]*9.81/2
    mask=np.zeros_like(F);mask[x["free"]]=1
    wf=[wbest(m) for m in MAIN]
    w=[tt(np.stack([v[i] for v in wf])) for i in range(3)]
    heads=[i for i,v in enumerate(wf) if len(v)>3]
    N,T=[tt(np.stack([wf[i][q] for i in heads])) for q in (3,4)]
    a,b=x["connectivity"].T;e=tt((x["xyz_m"][b]-x["xyz_m"][a])/x["length_m"][:,None])
    def model(t):
        def val(q):return tt(g[q])+t*tt(g1[q]-g[q])
        f=tt(F)+t*tt(Fp)
        z=(val("pool").T@(f*tt(mask)).reshape(-1,3)).reshape(-1)
        y=(z@w[0])*(1+torch.tanh(val("g")@w[1]))
        def coef(Y,W):return torch.bmm(Y[:,None,:],W)[:,0,:]
        u=coef(y,w[2])@val("U").T
        full=torch.zeros((len(wf),len(F)),dtype=t.dtype).index_copy(1,torch.as_tensor(x["free"]),u).reshape(len(wf),-1,3)
        n=((full[:,b]-full[:,a])*e).sum(2)*(tt(k)+t*tt(kp))
        nodal=torch.zeros_like(full).index_add(1,torch.as_tensor(b),n[:,:,None]*e).index_add(1,torch.as_tensor(a),-n[:,:,None]*e)
        r=(nodal.flatten(1)-f)[:,x["fixed"]]
        return u,n,r,coef(y[heads],N)@val("N").T,coef(y[heads],T)@val("T").T-f[x["fixed"]]
    vals,der=torch.autograd.functional.jvp(model,tt(d),tt(1.))
    def decode(v):
        u,n,r,N1,R1=[q.detach().numpy() for q in v];out={}
        for i,key in enumerate(MAIN):
            if i in heads:
                out[key]=(u[i],N1[heads.index(i)],R1[heads.index(i)])
                if key.startswith("0aP"):out[hard(key[-2:])]=(u[i],n[i],r[i])
            else:out[key]=(u[i],n[i],r[i])
        return out
    return decode(vals),decode(der)
def primal(x,j,mech,d):
    k=state(x,"H").copy();k[j]*=1-d;F=x[HD+"_F"].ravel().copy()
    if mech=="G":F[3*x["connectivity"][j]+2]+=9.81*x["H__mass"][j]*d/2
    G=graph(x,k);K=matrix(x,k=k)[2];out={"LU":[a[0] for a in direct(x,k,F[None])[0]]}
    for rid in MAIN:
        P=predict(G,wbest(rid),F[None],x,k);out[rid]=[v[0] for v in P]
        if rid.startswith("0aP"):out[hard(rid[-2:])]=[a[0] for a in recover(x,k,F[None],P[0])[0]]
    for seed in IDS:
        start=np.zeros(K.shape[0]) if not seed else out[netid(seed)][0]
        u=pcg.pcg(K,1/K.diagonal(),F[x["free"]],start,1e-12,20)[0]
        out[pc("T20",seed)]=[a[0] for a in recover(x,k,F[None],u[None])[0]]
    return out
def fixture():
    import torch
    torch.set_num_threads(1)
    t="dev_C1_S5_01";x=Library("dev").inputs(t);g=Fields(x)
    j=int(np.flatnonzero(x["member_ids"]=="2934")[0]);i=j-33
    blk=g.block(i,i+48,"G");lu,u0=g.reference();st=now()
    a,b=g.solveblock(lu,blk);A=ad_network(x,j,.1,"G")
    maximum=0.
    for m in MAIN+[hard(s) for s in SEEDS]:
        z=g.coefficients(wbest(latent(m)),"G",.1);v=g.decode(m,z,blk,.1)
        for k in [0,1]:
            for h in range(3):maximum=max(maximum,rel(v[k][h][:,33],A[k][m][h],h))
    need(maximum<1.e-9,"AD")
    y,diag=g.update(lu,u0,blk,(a,b),.1);P,V=g.recover(blk,.1,y[0].T,y[1].T)
    p=primal(x,j,"G",.1);p1=primal(x,j,"G",.1005);p2=primal(x,j,"G",.0995)
    e=[];bad={};_,_,B,fp,cp=blk
    for q,n in enumerate(Q):
        truth=p["LU"][q];v=V[q][:,33];vfd=(p1["LU"][q]-p2["LU"][q])/.001
        need(rel(P[q][:,33],truth,q)<1.e-10,"rank update")
        e.append(norm(v-vfd)/max(norm(v),TAU[q]/.1,.01*norm(truth)))
    wrong,_=g.update(lu,u0,g.block(i,i+48,"M"),(a,b*0),.1)
    bad["omitted_F_prime"]=norm(wrong[1,33]-y[1,33])/norm(y[1,33])
    bad["omitted_Dk_prime"]=abs(P[1][j,33]/.9)/norm(V[1][:,33])
    bad["wrong_member"]=norm(P[1][::-1,33]-p["LU"][1])/norm(p["LU"][1])
    bad["omitted_constraint_force"]=norm(g.cx)/norm(P[2][:,33])
    u,v=g.displacements(g.coefficients(wbest(netid(11)),"G",.1),blk,.1)
    timer=now();z,curv=g.pc20(blk,.1,u,v);dt=now()-timer
    p_err=rel(z[0,33],p[pc("T20",11)][0],0)
    need(p_err<1e-10 and max(e)<1e-5 and min(bad.values())>1.e-5,"negative controls")
    save("dev/directions.json",dict(tag=t,member="2934",block=48,device="CPU FP64",max_AD=maximum,
         FE_FD=e,controls=bad,pcg20_s=dt,pcg20_rel=p_err,rank=diag,peak_MiB=memory(),wall=now()-st))
    print(load("dev/directions.json"))
if __name__=="__main__":fixture()
