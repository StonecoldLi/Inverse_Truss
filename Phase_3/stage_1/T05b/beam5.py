"""Condensed symmetric Reissner member. SI core, observation units in names.

Vectorization of T05a/beam.py and T05a/local_check/solve.py. No I/O.
Axial-only chords at the space frame level; end spring rotations are relative
to the chord. Each straight chord solves the same beam with zero rotation.
"""
import numpy as np
from numpy.polynomial import Polynomial, Legendre

_DS5 = (0., .10, .25)
_RS5 = (0., .001, .002, .005, .01, .02)
_SD5 = dict(dx_mm=.02, mid_mm=.05, quarter_mm=.05, reaction_N=50.,
            plus_ue=5., minus_ue=5., center_ue=5/np.sqrt(2), flex_ue=5/np.sqrt(2),
            mean_ue=5/np.sqrt(2), diff_ue=5*np.sqrt(2))


def _interp5():
    knots = np.r_[-1., Legendre.basis(6).deriv().roots(), 1.]
    p = [Polynomial.fromroots(np.delete(knots, j)) for j in range(7)]
    return [q/q(t) for q,t in zip(p,knots)]


class _Grid5:
    def __init__(self, n, ratio):
        self.n=n
        self.size=m=3*n
        self.r=ratio
        self.poly=_interp5()
        self.xg,self.wg=np.polynomial.legendre.leggauss(12)
        def basis(x):
            j=np.minimum((x*n).astype(int),n//2-1)
            t=2*(x*n-j)-1
            h=np.zeros((len(x),m+1));b=np.zeros_like(h)
            for k,p in enumerate(self.poly):
                h[np.arange(len(x)),6*j+k]=p(t)
                b[np.arange(len(x)),6*j+k]=p.deriv()(t)*(2*n)
            return h[:,:-1],b[:,:-1]
        x=((1+self.xg[None,:]+2*np.arange(n//2)[:,None])/(2*n)).ravel()
        w=np.tile(self.wg,n//2)/(2*n)
        self.h,b=basis(x)
        self.theta,jac,_=self.shape(x)
        self.ds=jac*w
        self.arc=2*self.ds.sum()
        self.K=(b.T*(w/jac))@b
        self.G=self.h.T*self.ds
        cx=np.linspace(0,.5,16*n+1)
        self.ct,self.cj,self.ck=self.shape(cx)
        self.ch,self.cd=basis(cx)
        self.tip=self.cd[-1]

    def shape(self,x):
        t=np.pi*self.r*np.cos(np.pi*x)
        jac=np.hypot(1,t)
        return np.arctan(t),jac,-np.pi**2*self.r*np.sin(np.pi*x)/jac**3

    def solve(self,p,d,P,v0=None):
        # Six rows of physical constants. Stiffness, loads, angles use SI.
        L,rad,EA0,EI0,ks0,env=p
        EA=EA0*(1-d);EI=EI0*(1-d)
        u=EI/(L*L)
        e=u/EA;g=u/(ks0*(1-d));k=env*L/u
        A=self.K.copy()
        A[0,0]+=1/(1-d)
        v=np.zeros((len(L),self.size)) if v0 is None else v0.copy()
        for it in range(1,13):
            t=v@self.h.T
            ang=self.theta+t
            c=np.cos(ang);s=np.sin(ang)
            x0=-4*((np.sin(self.theta+t/2)*np.sin(t/2))@self.ds)
            C=2*((e[:,None]*c*c+g[:,None]*s*s)@self.ds)
            n=(P/u-k*x0)/(1+k*C)
            f=n*(e-g)
            W=(s*(1+f[:,None]*c))@self.G.T
            R=v@A.T+n[:,None]*W
            residual=abs(R).max(axis=1)
            if np.max(residual)<2e-12 or it==12:break
            geo=n[:,None]*(c+f[:,None]*(c*c-s*s))
            T=A+(self.G*geo[:,None,:])@self.h+(2*k/(1+k*C))[:,None,None]*W[:,:,None]*W[:,None,:]
            v-=np.linalg.solve(T,R[...,None])[...,0]
        N=u*n
        dx=L*(x0+n*C)
        dy=2*np.cos(self.theta+t/2)*np.sin(t/2)+f[:,None]*s*c
        mid=L*(self.r+dy@self.ds)
        q=len(self.ds)//2
        quarter=L*(self.r/np.sqrt(2)+dy[:,:q]@self.ds[:q])
        M=EI0/L*v[:,0]
        eq=abs(N+env*dx-P)
        moment=abs((EI/L)*(v@self.tip)-M-N*mid)
        stability=1-abs(n)*(1+abs(f))*(self.arc/np.pi)**2
        bend=(v@self.cd.T)/(L[:,None]*self.cj)
        phi=self.ct+v@self.ch.T
        local=(e*n)[:,None]*np.cos(phi)
        gamma=-(g*n)[:,None]*np.sin(phi)
        peak=np.zeros(len(L))
        for h in (rad,-rad):
            ref=1-(h/L)[:,None]*self.ck
            fibre=(local-h[:,None]*bend)/ref
            norm=np.hypot(1+fibre,gamma/ref)-1
            peak=np.maximum(peak,np.maximum(abs(fibre),abs(norm)).max(axis=1))
        # Chord coordinate gauge is wholly in the last half-span element.
        width=.05/L
        x=.5+width[:,None]*(self.xg-1)/2
        tg,jg,kg=self.shape(x)
        sg=jg*self.wg*.05
        g0=sg.sum(axis=1)
        offset=(rad/L)*np.sum(sg*kg,axis=1)/g0
        t0=1-2*self.n*width
        t=1+self.n*width[:,None]*(self.xg-1)
        rot=np.zeros_like(t);vl=np.zeros(len(L))
        for j,q in enumerate(self.poly[:-1]):
            rot+=v[:,j-6,None]*q(t)
            vl+=v[:,j-6]*q(t0)
        center=1e6*e*n*np.sum(np.cos(tg+rot)*sg,axis=1)/g0
        flex=2e6*rad*vl/g0
        plus=(center+flex)/(1-offset);minus=(center-flex)/(1+offset)
        return dict(dx_mm=1000*dx,mid_mm=1000*mid,quarter_mm=1000*quarter,
            reaction_N=N,center_ue=center,flex_ue=flex,offset=offset,
            plus_ue=plus,minus_ue=minus,mean_ue=(plus+minus)/2,diff_ue=plus-minus,
            peak=peak,eq_N=eq,moment_Nm=moment,residual=residual,stability=stability,
            iterations=np.full(len(L),it)),v


def _params5(members,forces,rest,scales):
    def col(k):
        return np.asarray([float(r[k]) for r in members])
    L=col('L');D=col('D');E=col('E')
    EA=E*col('A');EI=E*col('I')
    kap=np.where(np.isclose(D,.114),.50110,np.where(np.isclose(D,.159),.50128,np.nan))
    ks=kap*EA/(2*(1+col('nu')))
    rest=np.asarray(rest,float)
    F=np.asarray(forces,float)
    S=np.asarray(scales,float)
    if F.ndim!=2 or len(F)!=len(L) or rest.shape!=L.shape or S.ndim!=1:raise ValueError('member, force, rest or scale dimensions')
    # P=lambda*N0*(1+K_env*L/EA0) derives from the undamaged chord.
    P=F[:,:,None]*S[None,None,:]*(1+rest*L/EA)[:,None,None]
    p=np.array([L,D/2,EA,EI,ks,rest])
    return np.repeat(p,P.shape[1]*P.shape[2],axis=1),P.ravel(),P.shape


def _diff5(fine,coarse):
    err={k:abs(fine[k]-coarse[k]) for k in _SD5}
    sigma=np.max([err[k]/sd for k,sd in _SD5.items()],axis=0)
    rel=np.max([np.where(abs(fine[k])>sd,err[k]/np.maximum(abs(fine[k]),sd),0.) for k,sd in _SD5.items()],axis=0)
    return dict(err_dx=err['dx_mm'],err_mid=err['mid_mm'],err_quarter=err['quarter_mm'],
                err_N=err['reaction_N'],err_ue=np.maximum.reduce([err[k] for k in ('plus_ue','minus_ue','center_ue')]),
                err_sd=sigma,err_rel=rel)


def compute(members,forces,rest,scales):
    """All values have axes [member,d,abs_bow,load,lambda]. status is a bit mask."""
    p,P,shape=_params5(members,forces,rest,scales)
    dim=(shape[0],3,6,shape[1],shape[2])
    out={k:np.full(dim,np.nan) for k in [*_SD5,'offset','peak','eq_N','moment_Nm','residual',
        'stability','iterations','err_dx','err_mid','err_quarter','err_N','err_ue','err_sd','err_rel']}
    out['status']=np.full(dim,64,dtype=np.int16)
    good=np.isfinite(P)&np.all(np.isfinite(p)&(p>0),axis=0)&(p[0]>.8)
    index=np.flatnonzero(good)
    dst=tuple(np.unravel_index(np.arange(P.size),shape))
    def part(idx):
        if not idx.size:return
        key=(dst[0][idx],di,ri,dst[1][idx],dst[2][idx])
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                high,_=fine.solve(p[:,idx],d,P[idx])
                low,_=coarse.solve(p[:,idx],d,P[idx])
                high.update(_diff5(high,low))
        except (ArithmeticError,np.linalg.LinAlgError):
            if len(idx)==1:out['status'][key]=32
            else:
                part(idx[:len(idx)//2]);part(idx[len(idx)//2:])
            return
        code=np.zeros(len(idx),dtype=np.int16)
        for a in [high,low]:
            code[a['residual']>=2.e-12]|=1
            code[(a['eq_N']>=1.e-6)|(a['moment_Nm']>=.01)]|=2
            code[a['stability']<=0]|=4
            code[a['peak']>.002]|=8
            code[~np.all(np.isfinite(list(a.values())),axis=0)]|=32
        code[(high['err_sd']>=.1)|(high['err_rel']>=.01)]|=16
        for k,v in high.items():out[k][key]=v
        out['status'][key]=code
    for ri,r in enumerate(_RS5):
        fine,coarse=_Grid5(16,r),_Grid5(8,r)
        for di,d in enumerate(_DS5):
            for start in range(0,len(index),256):part(index[start:start+256])
    out['valid']=(out['status']==0).astype(np.int8)
    return out


def pathcheck(members,forces,rest):
    """Static loading/unloading at the largest d and |r|; only the supplied rods."""
    p,P,shape=_params5(members,forces,rest,[1.])
    d=.25;r=.02
    g=_Grid5(16,r)
    rows=[]
    for k in range(P.size):
        j,l=divmod(k,shape[1])
        row=dict(member=int(members[j]['member']),load_index=l,d=d,abs_bow=r,
                 step_sd=None,step_rel=None,direct_sd=None,zero_sd=None,
                 peak=None,min_stability=None,max_eq_N=None,max_moment_Nm=None,
                 max_residual=None,ok=0)
        rows.append(row)
        if not (np.isfinite(P[k]) and np.all(np.isfinite(p[:,k])) and np.all(p[:,k]>0) and p[0,k]>.8):
            continue
        try:
            one=p[:,k:k+1]
            force=P[k:k+1]
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                direct,_=g.solve(one,d,force)
                tracks={}
                for count in (8,16):
                    v=None;tracks[count]=[]
                    for i in range(1,2*count+1):
                        stage=force*(1-abs(i-count)/count)
                        z,v=g.solve(one,d,stage,v)
                        tracks[count].append(z)
                points=tracks[8]+tracks[16]
                measures=[_diff5(b,a) for a,b in zip(tracks[8],tracks[16][1::2])]
                def stat(op,key,seq):return float(op(record[key][0]for record in seq))
                def unloaded(record):
                    basic=dict(mid_mm=r*one[0,0]*1e3,quarter_mm=r*one[0,0]*1e3/np.sqrt(2))
                    return max(abs(record[t][0]-basic.get(t,0.))/sd for t,sd in _SD5.items())
                row.update(step_sd=stat(max,'err_sd',measures),step_rel=stat(max,'err_rel',measures),
                           direct_sd=float(_diff5(tracks[16][15],direct)['err_sd'][0]),
                           zero_sd=float(max(unloaded(a[-1]) for a in tracks.values())),
                           peak=stat(max,'peak',points),min_stability=stat(min,'stability',points),
                           max_eq_N=stat(max,'eq_N',points),max_moment_Nm=stat(max,'moment_Nm',points),
                           max_residual=stat(max,'residual',points))
                row['ok']=int(row['step_sd']<.1 and row['step_rel']<.01
                              and max(row['direct_sd'],row['zero_sd'])<1e-5
                              and row['peak']<=.002 and row['min_stability']>0
                              and row['max_eq_N']<1e-6 and row['max_moment_Nm']<.01
                              and row['max_residual']<2e-12)
        except (ArithmeticError,np.linalg.LinAlgError):
            continue
    return rows
