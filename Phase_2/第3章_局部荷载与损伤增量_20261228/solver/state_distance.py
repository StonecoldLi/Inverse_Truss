"""Differences of two prescribed single-member states, fixed external force.
Exact arithmetic here verifies the chosen binary primitive model only.
No observational input, damage search or localization is used.
"""
from dataclasses import dataclass
from enclosure import Q,lower,upper,require,norm_range,exact_ints,Enclosure
from reanalysis import np,Influence,refactor_change,ids_valid
from core import system
from repeat import output_index

E2=Q(1,50)
ABS=Q(1,10**8)  # 0.01 micrometres
SIGMA2=2*Q(1,800000)**2
def roundup(x,b=205):
    require(x>=0,'Nonnegative radius')
    return Q(-((-x.numerator<<b)//x.denominator),1<<b)
def verdict(low,high,threshold):
    if high<=threshold:return 1
    if low>threshold:return -1
    return 0

@dataclass
class Ball:
    vals:list
    bits:int
    err:Q
    def size(self):
        lo,hi=norm_range(self.vals,self.bits)
        return max(Q(0),lo-self.err),hi+self.err
    def minus(self,other):
        require(self.bits==other.bits and len(self.vals)==len(other.vals),'Mismatched readings')
        return Ball([a-b for a,b in zip(self.vals,other.vals)],self.bits,self.err+other.err)
    def error(self,pred):
        require(len(pred)==len(self.vals),'Output size')
        q,p=exact_ints(pred,self.bits)
        if self.bits==p:dev=[a-b for a,b in zip(q,self.vals)]
        else:dev=[a-(b<<(p-self.bits)) for a,b in zip(q,self.vals)]
        lo,hi=norm_range(dev,p)
        peak=Q(max(map(abs,dev)),1<<p)
        return max(Q(0),lo-self.err),hi+self.err,max(Q(0),peak-self.err),peak+self.err
    def floats(self):
        return np.asarray([a/(1<<self.bits) for a in self.vals])

class CertifiedSingles:
    """Certify K^-1 F and K^-1 b_i only once; form exact-rational bounds at every d."""
    def __init__(self,x,F,I):
        self.I=ids_valid(I,len(x['area_m2']))
        self.loads=len(F)
        require(self.loads>0,'Empty force set')
        B,_,_,_=system(x)
        applied=np.zeros((len(I),x['xyz_m'].size))
        applied[:,x['free']]=B[I].toarray()
        ic=Influence(x,np.vstack((F,applied)),self.I)
        audit=Enclosure(ic)
        self.diag=audit.diagnostics()
        self.q=audit.q
        self.fbits=160
        self.bits=self.q+self.fbits
        self.full=len(x['free'])
        self.u=audit.u0[:len(F)]
        self.hu=audit.u0[len(F):]
        self.eps=[roundup(audit.b*r) for r in audit.res0]
        self.constants=[]
        for j,i in enumerate(self.I):
            b=audit.B[i];k=Q(float(ic.k[i]))
            def prod(a):return Q(sum(a[l]*t for l,t in b),1<<(audit.bp+audit.q))
            b1=Q(sum(abs(t) for l,t in b),1<<audit.bp)
            hn=norm_range(self.hu[j],self.q)[1]
            herror=self.eps[len(F)+j]
            rho=k*prod(self.hu[j])
            dr=k*b1*herror
            require(rho-dr<=1 and rho+dr>=0,'Compliance outside [0,1]')
            self.constants.append((k,hn,herror,rho,dr,[(prod(v),b1*e) for v,e in zip(self.u,self.eps)]))
    def baseline(self,S):
        idx=output_index(S,self.full).tolist()
        require(len(set(idx))==len(idx),'Duplicate measured directions')
        return Ball([u[i] for u in self.u for i in idx],self.q,sum(self.eps[:self.loads]))
    def state(self,j,drop,S):
        require(0<=j<len(self.I),'Candidate slot')
        d=Q(float(drop));require(0<d<1,'Change must be in (0,1)')
        idx=output_index(S,self.full).tolist()
        require(len(set(idx))==len(idx),'Duplicate measured directions')
        k,hn,dh,rho,dr,data=self.constants[j]
        den=1-d*rho
        require(den>0,'Try an independently reassembled interval calculation')
        v=[];err=Q(0);unit=1<<self.fbits
        for a,da in data:
            t=round(unit*k*d*a/den)
            z=Q(t,unit)
            # |t_exact - z| <= |residual of z| / (1-d) using 0<=rho_exact<=1
            dt=(abs(den*z-k*d*a)+d*(abs(z)*dr+k*da))/(1-d)
            err+=abs(z)*dh+(hn+dh)*dt
            v.extend(t*self.hu[j][i] for i in idx)
        return Ball(v,self.bits,roundup(err))

class Distance:
    """The norm gap and both absolute and relative error checks, including weak results."""
    def __init__(self,target,baseline_range):
        self.ball=target
        a,b=baseline_range
        m,n=self.lo,self.hi=target.size()
        self.active=1 if m>max(Q(1,10**12),b/10**9) else (-1 if n<=max(Q(1,10**12),a/10**9) else 0)
        self.noise=verdict(m*m,n*n,SIGMA2)
    def score(self,p):
        a,b,c,d=self.ball.error(p)
        rel=1 if b<=self.lo*E2 else (-1 if a>self.hi*E2 else 0)
        return dict(max_um=upper(d*10**6),l2_um=upper(b*10**6),rel=upper(b/self.lo) if self.lo>0 and self.active==1 else '',
                    absolute=verdict(c,d,ABS),relative=rel if self.active==1 else ''),(a,b)
    def separate(self,errA,errB):
        a,b=errA;c,d=errB
        if 2*max(b,d)<self.lo:return 1
        if 2*max(a,c)>=self.hi:return -1
        return 0
    def info(self):
        return dict(active=self.active,below_noise=self.noise,norm_lo_um=lower(self.lo*10**6),
                    norm_hi_um=upper(self.hi*10**6),radius_um=upper(self.ball.err*10**6))

def single_values(ic,j,d,graph=()):
    """Return an assembled total, and independently computed increments."""
    I=ic.I[[j]];drops=np.array([d])
    direct=refactor_change(ic.x,ic.F,ic.B,ic.Bc,ic.k,ic.Y,I,drops)[1][0]
    pred=dict(tangent=ic.delta(I,drops,None,'tangent')[0],total=direct-ic.Y[0],
              update=ic.delta(I,drops)[0])
    for step,op in graph:
        pred['trained'+str(step)]=op.delta(I,drops)[0]
    return direct,pred

def degree_values(ic,j,a,b):
    rho=ic.S[j,j]
    z=ic.q[j,:,None]*ic.H[:,j][None,:]
    return dict(at_a=z*((b-a)/(1-a*rho)**2),
                direct_gap=z*((b-a)/((1-a*rho)*(1-b*rho))))

def assess(target,base,values):
    dis=Distance(target,base)
    checks={k:dis.score(p) for k,p in values.items()}
    return (dis,values,checks)

def contrast(first,second,A,B,extra=None):
    """A,B are the two actual total displacements at the selected components (loads concatenated)."""
    d0,xa,ca=first;d1,xb,cb=second
    g=d1.ball.minus(d0.ball)
    return g,{**{k:(B-A if k=='total' else xb[k]-xa[k]) for k in xa},**(extra or {})}

def evaluate_pair(base,first,second,A,B,extra=None):
    g,alts=contrast(first,second,A,B,extra)
    c=Distance(g,base)
    rec=c.info()
    for k,y in alts.items():
        row,_=c.score(y)
        if k in first[2]:
            l,ra=first[2][k];r,rb=second[2][k]
            row['separate']=c.separate(ra,rb)
            row['separate_cost_um']=upper(2*max(ra[1],rb[1])*10**6)
            row['both_rel']=int(l['relative']==r['relative']==1)
            row['both_abs']=int(l['absolute']==r['absolute']==1)
        for f,a in row.items():rec[k+'_'+f]=a
    return rec

