"""Single case. No label, routing key or condition is accepted by a fitted operator."""
import numpy as np
from scipy.special import logsumexp,expit
from scipy.optimize import brentq
from time import perf_counter
import ast

def original(code):
    env=dict(np=np,brentq=brentq)
    for src,names in zip(code,({'validate','coef','rank','namesof'},{'interval'})):
        tree=ast.parse(src)
        tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
        assert {f.name for f in tree.body}==names
        exec(compile(tree,'<T04-A selected functions>','exec'),env)
    rules={}
    for n in (16,32,64,128):
        x,w=np.polynomial.legendre.leggauss(n)
        rules[n]=((1+x)/2,w/2)
    env['rules']=rules
    return env

def posterior(env,a,b,h,first,selected):
    # Evaluate the T04-A integral on each member. Keep log evidences until partitioned.
    upper=.8/(1-.8*h)
    c=np.clip(np.divide(b,a,where=a>0,out=np.zeros_like(b)),0,upper)
    peak=c*(b-.5*a*c)
    der=b-a*c
    rad=96/np.maximum(1e-100,np.sqrt(der**2+96*a)+abs(der))
    left=np.minimum(c,rad)
    right=np.minimum(upper-c,rad)
    def area(order,ix):
        z,w=env['rules'][order]
        tot=0
        for r in (-left[ix],right[ix]):
            dc=r[:,None]*z
            u=np.exp(dc*(der[ix,None]-.5*a[ix,None]*dc))/(1+h[ix,None]*(c[ix,None]+dc))**2
            tot=tot+abs(r)*(u@w)
        return tot
    den=area(16,slice(None))
    ix=np.arange(len(h))
    maxerr=0.
    for n in (32,64,128):
        val=area(n,ix)
        err=abs(np.log(den[ix]/val))
        assert np.isfinite(err).all()
        den[ix]=val
        maxerr=max(maxerr,float(np.max(err[err<=1e-7],initial=0)))
        ix=ix[err>1e-7]
        if not len(ix):break
    assert not len(ix) and np.all(den>0)
    ell=peak+np.log(den/.8)
    total=logsumexp(ell)
    ld=total-np.log(len(h))
    inside=logsumexp(ell[selected])
    outside=logsumexp(ell[~selected])
    li=inside-outside if selected.any() and not selected.all() else ''
    assert np.isfinite(ld) and (li=='' or np.isfinite(li))
    assert np.isclose(np.logaddexp(inside,outside),total,rtol=2e-15,atol=1.e-12)
    lo=hi=''
    if first is not None:
        i=first
        def density(z):
            return np.exp(z*(der[i]-.5*a[i]*z))/(1+h[i]*(c[i]+z))**2
        bound=env['interval'](density,left[i],right[i],c[i],den[i])
        lo,hi=bound/(1+h[i]*bound)
        assert 0<=lo<hi<=.8000001
    return dict(prob=expit(ld),logit_d=ld,logit_in=li,lo=lo,hi=hi,quad_err=maxerr)

class Fitted:
    def __init__(self,env,T,h,ids,sigma,loc,direct=True):
        self.env=env
        self.keys=tuple(map(tuple,loc))
        self.ids=ids
        self.pos={k:i for i,k in enumerate(ids)}
        self.s=sigma
        self.h=h
        self.direct=direct
        self.W=np.ascontiguousarray((T/(np.sqrt(2)*sigma)).reshape(len(ids),-1))
        self.a=np.einsum('ij,ij->i',self.W,self.W)
        assert T.shape==(len(ids),len(loc),2) and len(set(self.keys))==len(loc)
        assert h.shape==(len(ids),) and len(self.pos)==len(ids) and np.all(1-.8*h>0)
        assert np.isfinite(self.W).all()
    def whiten(self,packet,*,coordinates,axis,units):
        if type(packet) is not dict or any(type(k) is not str for k in packet) or set(packet)!={'delta_mm','valid','sigma_mm','loads'}:
            raise ValueError('fields')
        if type(axis) is not str or axis!='Z' or type(units) is not str or units!='mm':
            raise ValueError('axis or unit')
        loads=packet['loads']
        if type(loads) is not tuple or any(type(k) is not str for k in loads) or loads!=('C06','W+X'):
            raise ValueError('load')
        p=len(self.keys)
        if type(coordinates) is not np.ndarray or coordinates.shape!=(p,3) or coordinates.dtype!=np.float64 or not np.isfinite(coordinates).all():
            raise ValueError('coordinates')
        slots={tuple(x):i for i,x in enumerate(coordinates)}
        if slots.keys()!=set(self.keys):raise ValueError('unknown, duplicate or missing point')
        j=[slots[x] for x in self.keys]
        s=packet['sigma_mm']
        if type(s) is not np.ndarray or s.dtype!=np.float64 or not np.array_equal(s,self.s):
            raise ValueError('sigma')
        z=dict(sigma_mm=s)
        for k,t in [('delta_mm',np.float64),('valid',bool)]:
            a=packet[k]
            if type(a) is not np.ndarray or a.shape!=(p,2) or a.dtype!=t:
                raise ValueError(k)
            z[k]=a[j]
        if not z['valid'].all() or not np.isfinite(z['delta_mm']).all():
            raise ValueError('invalid observation')
        return self.env['validate'](z)
    def __call__(self,packet,**metadata):
        start=perf_counter()
        y=self.whiten(packet,**metadata)
        z=np.linalg.norm(y)
        b=self.W@y
        c,d=self.env['coef'](self.a,b,self.h)
        if self.direct:
            r=np.linalg.norm(y-self.W*c[:,None],axis=1)
        else:
            r=np.sqrt(np.maximum(0,z*z+c*(self.a*c-2*b)))
        out,_=self.env['rank'](r,d,z,np.arange(len(r)),self.ids)
        assert not out.pop('screen')
        stop=perf_counter()
        mask=np.zeros(len(r),bool)
        if out['top']:
            mask[[self.pos[x] for x in out['top'].split('|')]]=True
        out.update(posterior(self.env,self.a,b,self.h,self.pos.get(out['first']),mask))
        out.update(ms=(stop-start)*1000,prob_ms=(perf_counter()-stop)*1000)
        return out
