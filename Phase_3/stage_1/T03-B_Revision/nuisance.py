"""Two-stage unknown X restraint estimation and member re-fit. No specific support ID is supplied."""
from driver import *
from core import *
from single import requests,table_rows
from fem import Model
from scipy.linalg import solve_triangular
def setup(m):
    sites=np.flatnonzero(m.f%3==0)
    # Only diagonal flexibilities are needed. Block solves cap memory.
    diag=[]
    for part in np.array_split(sites,(len(sites)+63)//64):
        ix=np.zeros((len(m.f),len(part)));ix[part,np.arange(len(part))]=1
        diag.extend(m.lu.solve(ix)[part,np.arange(len(part))])
    diag=np.array(diag);assert min(diag)>0.
    shifts=-1.e3*m.sensor[sites,:,None]*m.u[sites,None,:]/diag[:,None,None]
    return sites,shifts
def Wmatrix(x,sc):
    p=len(x['pick'])
    q=np.zeros((2*p,4))
    for j in range(2):
        q[j::2,2*j]=x['base'][:,j]/sc[j]*.05
        q[j::2,2*j+1]=3/np.sqrt(2)
    L=np.linalg.cholesky(np.eye(2*p)+q@q.T)
    return solve_triangular(L,np.eye(2*p),lower=True)
def one(m,sites,shifts,y,sc):
    tic=clock();x=m.x
    W=Wmatrix(x,sc);z=W@y
    yy=(shifts/sc).reshape(len(sites),-1)@W.T
    a=np.einsum('ij,ij->i',yy,yy);b=yy@z
    t1=duration(tic)
    out=[]
    for mode in ['Base','Rigid','Spring']:
        when=clock();eta=0.;support=-1;h=None;gain=0.;penalty=0.
        if mode!='Base':
            coeff=np.ones_like(b) if mode=='Rigid' else np.clip(np.divide(b,a,out=np.zeros_like(b),where=a>1.e-15),0.,1.)
            curve=coeff*(2*b-a*coeff)
            penalty=2.*np.log(len(a))+(np.log(len(y)) if mode=='Spring' else 0.)
            gain=float(np.max(curve))
            select=groups(curve,1)[0]
            if len(select)==1 and gain>penalty:
                support=sites[select[0]];eta=float(coeff[select[0]])
        if support>=0:
            du,T,rho,h=m.discrete(support,eta)
            adjusted=z-W@(du/sc).ravel()
        else:
            T=x['T'];rho=x['rho'];adjusted=z
        t=(T/sc).reshape(len(T),-1)@W.T
        top,n,d,s,v,cl,over=ranked(t,adjusted,rho)
        obs_ms=t1+duration(when)
        out.append(row(x,'A2'+mode,top,n,d,s,v,obs_ms,clipped=cl,over=over,scan_x=0 if mode=='Base' else len(sites),
                x_dof=int(m.f[support]) if support>=0 else '',eta=eta,extra_stiffness_N_m='rigid' if eta==1 else eta/((1-eta)*h) if h else 0.,
                support_gain=gain,penalty=penalty))
    return out
def main():
    req=requests();cost=[];rows=[];tests=[]
    for g in split:
        if int(g)>=25:continue
        start=clock()
        x=graph(g);v=load_y(g,x);m=Model(x)
        sites,shifts=setup(m)
        prep=duration(start)
        z=sites[len(sites)//2];i=len(x['rho'])//2
        for eta in (.4,1.):
            du,T,rho,h=m.discrete(z,eta)
            stiffness=None if eta==1 else eta/((1-eta)*h)
            r=m.direct([i],[.25],z,stiffness)
            err=np.max(abs(r-du-T[i]*.25/(1.-.25*rho[i])))
            assert err<1e-7 and np.max(abs(du-shifts[len(sites)//2]*eta))<1e-7
            tests.append(dict(g=g,x_dof=m.f[z],eta=eta,bar=x['member_ids'][i],max_error_mm=err))
        tic=clock()
        for j in req[g]:
            y,sc=obs(v,j)
            rows.extend(attach(one(m,sites,shifts,y,sc),g,j))
        cost.append(dict(g=g,prep_ms=prep,compute_ms=duration(tic),n=len(req[g]),sites=len(sites)))
    assert len(rows)==1125*3
    table('pred/bias.csv',rows,table_rows(rows));table('pred/bias_cost.csv',cost);table('pred/bias_tests.csv',tests)
    result=dict(rows=len(rows),source=code('run.py core.py fem.py single.py nuisance.py plan.md config.json bias_spec.md'),
                 direct=len(tests),max_error=max(t['max_error_mm'] for t in tests),sha=sha('pred/bias.csv'),time=now())
    dump('pred/bias.json',result)
    return result
