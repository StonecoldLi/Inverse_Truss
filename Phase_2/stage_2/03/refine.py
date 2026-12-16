"""Post-hoc diagnostic only. Keep the original FD result and validity flags unchanged."""
from directions import *
def refine():
    lib=Library("dev");results=[]
    for r in rows("directions.csv"):
        if r["fd_pass"]=="True":continue
        name=r["method"];_,seed,step=name.split("_");step=int(step)
        x=lib.inputs(r["tag"]);j,=np.flatnonzero(x["member_ids"]==r["member"])
        F=x[HD+"_F"].ravel();Fp=F*0;f=x["free"]
        if r["mechanism"]=="G":Fp[3*x["connectivity"][j]+2]=x["H__mass"][j]*9.81/2
        k=state(x,"H");kp=k*0;kp[j]=-k[j]
        W=weights("0bP_130_"+seed) if seed!="0" else None
        if W is None:u0=up=F[f]*0
        else:u0,up,_,_=neural(graph(x,k),graph(x,k+kp),x,k,kp,F,Fp,W)
        u,v=expand(matrix(x,k=k)[2],matrix(x,k=kp)[2],F[f],Fp[f],u0,up)[step]
        jvp=unpack(x,k,kp,Fp,u,v)[Q.index(r["q"])]
        def calc(d):
            kd=k+d*kp;Fd=F+d*Fp
            return solve(x,"H",Fd,W,step,ready=(kd,matrix(x,k=kd)[2],1/matrix(x,k=kd)[2].diagonal()))[0][Q.index(r["q"])][0]
        base=calc(0)
        def err(h):
            fd=(-3*base+4*calc(h)-calc(2*h))/(2*h)
            return norm(fd-jvp)/max(norm(jvp),float(r["tau"])/.1)
        e0=err(.0005);e1=err(.00025);e2=err(.000125)
        need(abs(e0-float(r["fd_fine"]))<1e-8,"reproduce")
        results.append(dict(**r,at_00025=e1,at_000125=e2,ratio1=e0/e1,ratio2=e1/e2))
    if results:table("failures/fd.csv",results)
    print("original failures",len(results),"refined max",max([i["at_000125"] for i in results] or [0]))
if __name__=="__main__":refine()
