"""One RHS and 30 combinations, fixed first F1 per scale. File I/O on its own clock."""
from metrics import *
def run():
    dev=Library("dev");Cmat=combos();io=[];logs=[]
    nets={f"{a}_{s}":weights(f"{a}P_130_{s}") for a in ("0a","0b","1a","1b") for s in (11,29,47)}
    for scale in range(1,6):
        tag=f"dev_F1_S{scale}_01"
        x=dev.inputs(tag);k=state(x,"H");f=x["free"]
        for rep in range(-1,20):
            st=now();x=dev.inputs(tag);dt=now()-st
            io.append(dict(tag=tag,rep=rep,read_sha_unpack_s=dt))
        for n in (1,30):
            full=loads(x,[HD] if n==1 else H[8:]);base=loads(x,H[:8])
            lu=splu(matrix(x,k=k)[2].tocsc())
            cache={flag:graph(x,k,flag) for flag in [True,False]}
            for rep in range(-1,20):
                for cached in (False,True):
                    for mode in (["direct"] if n==1 else ["direct","basis"]):
                        F=full if mode=="direct" else base
                        for label in ["LU",*nets]:
                            if mode=="basis" and label=="LU":continue
                            meta=dict(tag=tag,n=n,rep=rep,cached=cached,mode=mode,method=label)
                            if label=="LU":
                                start=now()
                                if cached:
                                    t1=start;solver=lu
                                else:
                                    A=matrix(x,k=k)[2];t1=now();solver=splu(A.tocsc())
                                t2=now();u=solver.solve(F[:,f].T.copy()).T;t3=now()
                                Y=recover(x,k,F,u)[0];t4=now()
                            else:
                                W=nets[label];direct_head=len(W)>3
                                start=now()
                                G=cache[direct_head] if cached else graph(x,k,direct_head)
                                t1=t2=now()
                                if direct_head:
                                    Y=predict(G,W,F,x,k);t3=t4=now()
                                else:
                                    h=encode(W,code(G,F),G["g"])[0]
                                    u=(h@W[2])@G["U"].T;t3=now()
                                    Y=recover(x,k,F,u)[0];t4=now()
                            if mode=="basis":Y=[Cmat@v for v in Y]
                            end=now()
                            logs.append(dict(**meta,build=t1-start,factor=t2-t1,solve=t3-t2,recovery=t4-t3,
                                  combination=end-t4,transfer=0.,total=end-start))
        print(tag,flush=True)
    table("benchmark.csv",logs);table("io.csv",io)
if __name__=="__main__":
    t0=now();run();dump("logs/benchmark.json",dict(wall_s=now()-t0,peak_MiB=memory()))
