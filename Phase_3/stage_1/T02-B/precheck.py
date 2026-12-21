from packet import *
from scipy.linalg import solve
def main():
    tests=[];pairs=[]
    for g in G:
        x=trusted(g);s=Truss(x);p=psize(x)
        # Independent dense assembly, no template reuse.
        K=np.zeros((x['xyz_m'].size,)*2)
        for j,(a,b) in enumerate(x['connectivity']):
            l=x['xyz_m'][b]-x['xyz_m'][a];L=np.linalg.norm(l)
            w=np.r_[-l,l]/L
            idx=np.r_[3*a:3*a+3,3*b:3*b+3]
            K[np.ix_(idx,idx)]+=x['E_Pa'][j]*x['area_m2'][j]/L*np.outer(w,w)
        f=x['free'];u=solve(K[np.ix_(f,f)],s.F,assume_a='pos')
        base=u[s.rows]*1000;v=np.maximum(.005*np.sqrt(np.mean(base**2,axis=0)),.01)
        need(max(abs(v-x['sigma']))<1e-12 and np.max(abs(base-x['base']))<1e-8,'independent calibration')
        for n in [len(base),len(base)//2,len(base)//4,p,(len(base)+19)//20,(len(base)+99)//100]:
            for l,name in enumerate(loads):
                sub=max(.005*np.sqrt(np.mean(base[:n,l]**2)),.01)
                pairs.append(dict(graph=g,n=n,load=name,registered=x['sigma'][l],independent=v[l],wrong_subset=sub,delta=abs(x['sigma'][l]-v[l]),passes=1))
        b=x['base'][None,:p,:2];z=raw(x,p,'main',b.copy(),b.copy());h=seal(z)
        need(not accept(x,z,p,'main',h).any(),'zero')
        for key in ['scale','subset','order','swap','wrong_load','mask','current_valid','missing','third','nan','unit','registry']:
            q={k:a.copy() for k,a in z.items()}
            if key=='scale':q['sigma'][0]+=1e-8
            elif key=='subset':q['sigma']=np.maximum(.005*np.sqrt(np.mean(b[0]**2,axis=0)),.01)
            elif key=='order':q['nodes']=q['nodes'][::-1]
            elif key=='swap':q['baseline']=q['baseline'][:,:,::-1]
            elif key=='wrong_load':q['loads']=q['loads'][::-1]
            elif key=='mask':q['base_valid'][0,0,0]=False
            elif key=='current_valid':q['current_valid'][0,0,0]=False
            elif key=='missing':del q['baseline']
            elif key=='third':q['hidden']=1
            elif key=='nan':q['current'][0,0,0]=np.nan
            elif key=='unit':q['unit']=np.array('m')
            else:q['current'][0,0,1]+=1
            try:accept(x,q,p,'main',h)
            except ValueError as e:tests.append(dict(graph=g,case=key,reason=str(e),rejected=1))
            else:raise ValueError((g,key))
        try:paired(b,b,np.zeros_like(b,bool),np.ones_like(b,bool))
        except ValueError as e:tests.append(dict(graph=g,case='missing_extra',reason=str(e),rejected=1))
        else:raise ValueError('unpaired')
    table('validation/calibration.csv',pairs);table('validation/refusal.csv',tests)
    dump('validation/pass.json',dict(registry=obj('pin.json'),calibration=len(pairs),rejected=len(tests),code=hashfile('packet.py')))
    return dict(pairs=len(pairs),tests=len(tests))
