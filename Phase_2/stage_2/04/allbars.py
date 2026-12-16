"""Blind all-member C06 prediction. Columns are independent scalar parameters, no response labels."""
from exam import *
from scipy.sparse.csgraph import dijkstra
CHUNK=48
ARMS=MAIN+[hard(s) for s in SEEDS]+[pc("T20",s) for s in IDS]+["LU"]
def short(m):return m.startswith("recover_")
def cold(m):return "_T20_" in m
def latent(m):return "0aP_130_"+m.split("_")[-1] if short(m) else m
def inner(a,b):return np.einsum("ij,ij->j",a,b)
def col(a,b):return np.einsum("ij,ij->i",a,b)
class Fields:
    def __init__(self,x):
        self.x=x;self.k=state(x,"H");self.m=len(self.k);self.f=x["free"];self.c=x["fixed"]
        self.p,self.i,self.j,l,e,*_=geom(x);self.nd=len(self.p)*3
        self.G=graph(x,self.k);self.F=x[HD+"_F"].ravel()
        self.b,self.A,self.K=matrix(x,k=self.k);self.J=self.b[:,self.f].tocsr();self.bc=self.b[:,self.c].tocsr()
        self.D=self.K.diagonal()
        self.ends=(3*x["connectivity"][:,:,None]+np.arange(3)).reshape(self.m,6)
        self.rhs=sp.csr_matrix((np.repeat(9.81*x["H__mass"]/2,2),self.ends[:,[2,5]].ravel(),np.arange(0,2*self.m+1,2)),shape=(self.m,self.nd))
        self.fp=self.rhs[:,self.f];self.cp=self.rhs[:,self.c]
        self.fx=self.F[self.f];self.cx=self.F[self.c]
        self.uf=np.zeros((self.nd,54));self.uf[self.f]=self.G["U"]
        self.nb=self.b@self.uf
        # pool(d)=pool0+d*pool1; the changing terms are the two incident messages.
        n=len(self.p);g=self.G;pool=g["pool"];att=pool[:,6:10];self.z=code(g,self.F[None])
        mask=np.zeros(self.nd);mask[self.f]=1;mask=mask.reshape(-1,3)
        F0=self.F.reshape(-1,3)*mask
        degree=np.bincount(np.r_[self.i,self.j],minlength=n)
        self.z1=np.zeros((self.m,14,3));self.z2=self.z1.copy()
        self.zg=self.z1.copy()
        for i,j in ((self.i,self.j),(self.j,self.i)):
            v=-att[j]/degree[i,None]
            self.z1[:,10:]+=v[:,:,None]*F0[i,None,:]
            amp=(x["H__mass"]*9.81/2)*mask[i,2]
            self.z2[:,10:,2]+=v*amp[:,None]
            self.zg[:,:,2]+=pool[i]*amp[:,None]
        self.z1,self.z2,self.zg=[a.reshape(self.m,-1) for a in (self.z1,self.z2,self.zg)]
        a,b=((2*self.p[:,:2]-self.p[:,:2].max(0)-self.p[:,:2].min(0))/np.ptp(self.p[:,:2],axis=0)).T
        da=(a[self.i]+a[self.j])/2;db=(b[self.i]+b[self.j])/2
        self.gp=.02*np.column_stack((da,db,da*db,e[:,2]**2))
    def coefficients(self,w,mode,d):
        # Exact batched forward JVP of the FP64 structural gate and its load projection.
        g=self.G;G=mode=="G";z1=self.z1+self.zg if G else self.z1
        z=self.z+d*z1+(d*d)*self.z2*G;dz=z1+(2*d)*self.z2*G
        t0=g["g"]@w[1];tp=self.gp@w[1][-4:]
        a=np.tanh(t0+d*tp);y=z@w[0]
        h=y*(1+a);dh=(dz@w[0])*(1+a)+y*(1-a*a)*tp
        v=np.column_stack(w[2:])
        return np.stack([h@v,dh@v])
    def block(self,start,end,mode):
        sl=slice(start,end);ix=np.arange(start,end)
        B=self.J[sl].T.toarray(order="C")
        fp=self.fp[sl].T.toarray(order="C") if mode=="G" else np.zeros_like(B)
        cp=self.cp[sl].T.toarray(order="C") if mode=="G" else np.zeros((len(self.c),len(ix)))
        return sl,ix,B,fp,cp
    def displacements(self,z,blk,d):
        sl,ix,*_=blk
        co=z[:,sl,:54];n=len(ix)
        both=self.uf@co.reshape(n*2,54).T
        a,b=both[:,:n],both[:,n:];rows=self.ends[sl];cols=np.arange(n)[:,None]
        b[rows,cols]+=.025*(a[rows,cols]+d*b[rows,cols]);a[rows,cols]*=1+.025*d
        return a[self.f],b[self.f]
    def recover(self,blk,d,u,v):
        sl,ix,B,fp,cp=blk;colidx=np.arange(len(ix))
        n=self.k[:,None]*(self.J@u);dn=self.k[:,None]*(self.J@v)
        dn[ix,colidx]=(1-d)*dn[ix,colidx]-n[ix,colidx];n[ix,colidx]*=1-d
        r=self.bc.T@n-self.cx[:,None]-d*cp;dr=self.bc.T@dn-cp
        return (u,n,r),(v,dn,dr)
    def decode(self,arm,z,blk,d):
        sl,ix,B,fp,cp=blk
        if arm=="LU" or cold(arm):u,v=z[0,sl].T,z[1,sl].T
        else:u,v=self.displacements(z,blk,d)
        if z.shape[-1]!=170 or short(arm) or arm=="LU" or cold(arm):return self.recover(blk,d,u,v)
        j=np.arange(len(ix));a,b=z[:,sl]
        n=self.G["N"]@a[:,54:134].T;dn=self.G["N"]@b[:,54:134].T
        dn[ix,j]=(1-d)*dn[ix,j]-n[ix,j];n[ix,j]*=1-d
        r=self.G["T"]@a[:,134:].T-self.cx[:,None]-d*cp
        dr=self.G["T"]@b[:,134:].T-cp
        return (u,n,r),(v,dn,dr)
    def pc20(self,blk,d,u,du):
        sl,ix,B,fp,cp=blk
        k=self.k[sl];diag=-B*B*k;D=1/(self.D[:,None]+d*diag);Dp=-diag*D*D
        def mv(p,dp):
            t=inner(B,p)*k
            return self.K@p-B*(d*t),self.K@dp-B*(t+d*k*inner(B,dp))
        y,dy=mv(u,du);f=self.fx[:,None]+d*fp
        r=f-y;dr=fp-dy;p=D*r;dp=Dp*r+D*dr
        h=inner(r,p);dh=inner(dr,p)+inner(r,dp)
        lowest=np.inf
        for step in range(20):
            ap,dap=mv(p,dp);q=inner(p,ap);dq=inner(dp,ap)+inner(p,dap)
            need(np.all(q>0) and np.all(h>0),"PCG curvature")
            lowest=min(lowest,q.min());a=h/q;da=(dh-a*dq)/q
            u=u+p*a;du=du+p*da+dp*a
            r=r-a*ap;dr=dr-da*ap-a*dap
            if step==19:break
            need(np.all(inner(r,r)>1e-24*inner(f,f)),"early PCG branch")
            z=D*r;dz=Dp*r+D*dr;new=inner(r,z);dnew=inner(dr,z)+inner(r,dz)
            beta=new/h;db=(dnew-beta*dh)/h
            p,dp=z+p*beta,dz+p*db+dp*beta
            h,dh=new,dnew
        return np.stack([u.T,du.T]),lowest
    def reference(self):
        lu=splu(self.K.tocsc());u=lu.solve(self.fx)
        return lu,u
    def update(self,lu,u0,blk,ab,d):
        sl,ix,B,fp,cp=blk;a,b=ab;k=self.k[sl]
        den=1-d*k*inner(B,a)
        z=u0[:,None]+d*b
        with np.errstate(divide="ignore",invalid="ignore"):
            u=z+a*(d*k*inner(B,z)/den)
            up=b+a*(k*inner(B,u+d*b)/den)
        def residual():
            r=self.K@u-B*(d*k*inner(B,u))-self.fx[:,None]-d*fp
            v=fp+B*(k*inner(B,u))
            s=self.K@up-B*(d*k*inner(B,up))-v
            return np.maximum(norm(r,axis=0)/norm(self.fx),norm(s,axis=0)/np.maximum(norm(v,axis=0),1.))
        err=residual();bad=np.flatnonzero((den<1.e-6)|~np.isfinite(err)|(err>1.e-9))
        for j in bad:
            vec=self.J[ix[j]];M=splu((self.K-d*k[j]*(vec.T@vec)).tocsc())
            u[:,j]=M.solve(self.fx+d*fp[:,j]);up[:,j]=M.solve(fp[:,j]+B[:,j]*(k[j]*(B[:,j]@u[:,j])))
        err=residual() if len(bad) else err
        need(np.max(err)<1.e-9,"rank-one residual")
        return np.stack([u.T,up.T]),[den.min(),err.max(),len(bad)]
    def solveblock(self,lu,blk):
        return lu.solve(blk[2]),lu.solve(blk[3])
def slug(mech,d):return mech+("10" if d else "00")
def produce_E(tag):
    begin=now();x=unpack("inputs/"+tag+".npz");g=Fields(x)
    root=f"directions/{tag}/"
    receipt_name=root+"manifest.json"
    if (O/receipt_name).exists():return tag
    lu,u0=g.reference();log=[];files={}
    for mech in ("M","G"):
        for d in (0.,.10):
            prefix=root+slug(mech,d)+"/"
            for arm in MAIN:
                z=g.coefficients(wbest(arm),mech,d)
                name=prefix+arm+".npy";np.save(file(name),z);files[name]=digest(name)
    data={}
    for arm in ["LU",*[pc("T20",s) for s in IDS]]:
        for mech in ("M","G"):
            for d in (0.,.10):
                name=root+slug(mech,d)+"/"+arm+".npy"
                data[arm,mech,d]=np.lib.format.open_memmap(file(name),mode="w+",dtype=float,shape=(2,g.m,len(g.f)))
    for i in range(0,g.m,CHUNK):
        end=min(i+CHUNK,g.m);blk=g.block(i,end,"G");a,b=g.solveblock(lu,blk)
        for mech in ("M","G"):
            blk=g.block(i,end,mech)
            for d in (0.,.10):
                ref,diag=g.update(lu,u0,blk,(a,b if mech=="G" else b*0),d)
                data["LU",mech,d][:,i:end]=ref
                low=np.inf
                for seed in IDS:
                    if seed:
                        z=np.load(O/(root+slug(mech,d)+"/"+netid(seed)+".npy"),mmap_mode="r")
                        u,v=g.displacements(z,blk,d)
                    else:u,v=np.zeros_like(blk[2]),np.zeros_like(blk[2])
                    y,curv=g.pc20(blk,d,u,v);low=min(low,curv)
                    data[pc("T20",seed),mech,d][:,i:end]=y
                log.append(dict(start=i,end=end,mode=mech,d=d,den=diag[0],residual=diag[1],fallback=diag[2],pKp=low))
    for k,array in data.items():
        array.flush();name=Path(array.filename).relative_to(O).as_posix();files[name]=digest(name)
    savecsv(root+"checks.csv",log);files[root+"checks.csv"]=digest(root+"checks.csv")
    save(receipt_name,dict(tag=tag,bars=g.m,lock=digest("lock.json"),input=digest("inputs/"+tag+".npz"),files=files,
                            wall_s=now()-begin,peak=memory()))
    return tag
