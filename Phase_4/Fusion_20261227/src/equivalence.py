"""Controlled counterexample on common 11 chords.
The material-only lookalike lies below the old 10% severity range.
Known member and equal-prior simple hypotheses are optimistic by design.
"""
from common import *
from arch_law import *
from patch_model import get_model
from scipy.special import ndtr,ndtri
SITES=[1,2,3,4,6,7,9]
def model(soft):
    z=get_model('22',bool(soft),subset=SITES)
    V=z['V']
    z['T']=V*(z['k']/z['rho'])[None,:]
    z['env']=z['k']*(1.-z['rho'])/z['rho']
    fn=(z['B']@z['T'])*z['k'][:,None]
    fn[np.diag_indices(11)]=-z['env']
    assert np.max(abs(z['B'].T@fn+z['springs'][:,None]*z['T']))<1e-5
    z['Fshape']=fn
    return z
def pair(z,den,mode):
    L=z['L'];rho=z['rho'];N=z['N']
    a=L[:,None]/den*np.eye(2)[mode-1];zero=a*0
    b=cshape(a)
    d=b/(1.+b)
    dx,dg,f=rod(L,a,d*0,N,rho,check=True)
    dx2,_,f2=rod(L,zero,d,N,rho,check=True)
    e=1e-6
    dnum=(rod(L,a,d*0+e,N,rho)[0]-rod(L,a,d*0-e,N,rho)[0])/(2*e)
    assert np.max(abs(dnum-dg)/np.maximum(abs(dg),1e-14))<1e-6
    sc=N*L[:,None]/EA*rho[:,None]*d[:,None]/(1.-rho*d)[:,None]
    assert abs(dx2-sc).max()<1e-16
    test=rod(L,a,d*0,N*1e-6,rho)[0]
    assert np.max(abs(test/1e-6-dx2)/np.maximum(abs(dx2),1e-13))<1e-6
    assert np.max(abs((f-f2)+(dx-dx2)*z['env'][:,None]))<1e-7
    rows=[]
    for j,eid in enumerate(z['edges']):
        gap=(dx-dx2)[j]
        g=z['T'][:,j,None]*gap[None,:]*1e6
        gf=z['Fshape'][:,j]*gap[2]
        a0=np.linalg.norm(g[:,:2])
        s=np.linalg.norm(z['T'][:,j,None]*dx[j,:2]*1e6)
        a1=np.linalg.norm(g[2::3,:2])
        p=np.sqrt(2)*1.25
        r=1/(2*np.sqrt(2)*ndtri(.95))
        rows.append(dict(soft=z['soft'],den=den,mode=mode,edge=eid,L_m=L[j],amp_mm=1000*L[j]/den,
          d_matched=d[j],full_B_um=s,full_gap_um=a0,Z_gap_um=a1,RMS_C_gap_um=np.sqrt(np.mean(g[:,2]**2)),RMS_C_gap_N=np.sqrt(np.mean(gf**2)),
          B_vs_zero=ndtr(-s/(2*p)),B_vs_M=ndtr(-a0/(2*p)),B_vs_M_Z=ndtr(-a1/(2*p)),single_sd_for5_um=a0*r,
          B_vs_M_ten_times=ndtr(-np.sqrt(10)*a0/(2*p)),max_N_over_PE=np.max(abs(f[j]*L[j]**2/(np.pi**2*EI)))))
    return rows
def run():
    data=[];agg=[]
    for soft in [0,1]:
        z=model(soft)
        for den in [1000,3000]:
            for mode in [1,2]:
                v=pair(z,den,mode);data+=v
                out=dict(soft=soft,den=den,mode=mode,n=len(v))
                for name in list(v[0])[5:]:
                    a=np.array([r[name] for r in v])
                    out.update({name+'_'+s:w for s,w in [('min',a.min()),('median',np.median(a)),('max',a.max())]})
                agg.append(out)
                print(soft,den,mode,*[round(out[q],7) for q in ['d_matched_median','full_B_um_median','full_gap_um_median','B_vs_M_min','B_vs_M_median','single_sd_for5_um_median','RMS_C_gap_um_max']])
    save('equivalent_pairs.csv',data);save('equivalent_summary.csv',agg)
    print('I',I, 'Di',Di)
if __name__=='__main__':run()
