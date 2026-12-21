from run import *
import numpy as np
def main():
    ref=obj(H/'physics/mirror.json')
    b=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2)
    k=2e8/np.sqrt(2)
    K=k*b.T@b
    f=[0.,-1e5]
    u=np.linalg.solve(K,f)
    V=np.linalg.solve(K,b.T)*(k*(b@u))*1000
    rho=k*np.diag(b@np.linalg.solve(K,b.T))
    out=[]
    for i,r in enumerate(ref['rods']):
        y=np.linalg.solve(K-.1*k*np.outer(b[i],b[i]),f)
        need(np.max(np.abs(y*1000-[r['ux_mm'],r['uz_mm']]))<1e-12,'archive mirror')
        for sel,ix in [('Z',[1]),('XZ',[0,1])]:
            z=(y-u)[ix]*1000
            A=V[ix]
            a=np.clip(A.T@z/np.sum(A*A,axis=0),0,.8/(1-.8*rho))
            dist=np.linalg.norm(z[:,None]-a*A,axis=0)
            tied=np.where(dist<=min(dist)+1e-10)[0]+1
            need(tied.tolist()==([1,2] if sel=='Z' else [i+1]),'mirror equivalence')
            out.append(dict(truth=i+1,read=sel,ux_mm=y[0]*1000,uz_mm=y[1]*1000,rank=int(np.linalg.matrix_rank(A)),
                d1=a[0]/(1+rho[0]*a[0]),d2=a[1]/(1+rho[1]*a[1]),r1_mm=dist[0],r2_mm=dist[1],
                group='|'.join(map(str,tied)),nearest_other_mm=dist[1-i],passed=1))
    table('mirror.csv',out)
    print(out)
    return dict(pass_count=4,same_d_x_gap_mm=out[3]['ux_mm']-out[1]['ux_mm'],archive=stamp(H/'physics/mirror.json'))
