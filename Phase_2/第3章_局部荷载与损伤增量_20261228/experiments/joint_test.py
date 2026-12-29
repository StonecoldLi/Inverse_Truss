"""Reproducible checks on the user-facing joint query and sensitivity, including input validation."""
from bridge import *
import copy
sys.path.insert(0,str(ROOT))
import joint
from joint_load import JointResponse
from model_io import parse
from output_space import fit

def main(out):
    src=INPUT/'examples/G49_6.json';case=parse(src);x=case.x;q=joint.sample()
    I,S,F,W,blocks=joint.prepare(case,q);Y,sy=exact(x,F,True)
    test=[];details=[]
    def ok(name,flag,val=''):
        assert flag,(name,val)
        test.append(dict(test=name,result='OK',value=val))
    lib=JointResponse(x,sy,I,S,F,W)
    def expect(errata,name):
        v=copy.deepcopy(q);errata(v)
        try:joint.prepare(case,v)
        except ValueError:ok(name,True)
        else:raise AssertionError('Must reject '+name)
    expect(lambda p:p['candidates'].append(p['candidates'][0]),'Repeated candidate')
    expect(lambda p:p['observations'].append(p['observations'][0]),'Repeated observation')
    expect(lambda p:p['observations'].append([999000,'X']),'Unknown ID')
    expect(lambda p:p['queries'][0]['points'][0].__setitem__(1,float('nan')),'Nonfinite point')
    expect(lambda p:p['queries'][0]['changes'][0].__setitem__(0,1235),'Unknown candidate')
    expect(lambda p:p['queries'][0]['changes'][0].__setitem__(1,1),'Fracture')
    expect(lambda p:p['queries'][0].__setitem__('mode','other'),'Unknown convention')
    expect(lambda p:p['queries'][0]['changes'].append(p['queries'][0]['changes'][0]),'Repeated member')
    expect(lambda p:p['queries'][0]['coeff'].pop(),'Incomplete combination')
    expect(lambda p:p['queries'].append(p['queries'][0]),'Repeated query')
    # Verify the loaded solver output and its analytical derivative, not just the dual matrix.
    from row_certificate import Q
    for ids,args in blocks:
        nodes,P,idx,d,c,grav=args
        y=lib.batch(*args,jacobian=True);om=lib.batch(*args)
        ok('Identical response with derivative '+str(ids),max(abs(z-v).max() for z,v in zip(y,om))==0.)
        for row,t in enumerate(ids):
            d0=np.zeros(len(I));d0[idx[row]]=d[row]
            indices=np.arange(len(I))[None]
            def response(dz):
                return lib.batch(nodes[row:row+1],P[row:row+1],indices,dz[None],c[row:row+1],
                         None if grav is None else grav[row:row+1])[1][0]
            centre=response(d0)
            ok('Zero augmentation '+str(t),abs(y[1][row]-centre).max()<1.e-14)
            for j in range(len(I)):
                ddir=np.zeros_like(d0);ddir[j]=1.
                for step in [1.e-5,1.e-6]:
                    right=response(d0+step*ddir)
                    if d0[j]>0:df=(right-response(d0-step*ddir))/(2.*step);scheme='centred'
                    else:df=(-3.*centre+4.*right-response(d0+2*step*ddir))/(2.*step);scheme='one_sided'
                    error=abs(df-y[3][row,:,j]).max()
                    details.append(dict(query=q['queries'][t]['name'],member=q['candidates'][j],method=scheme,
                                      step=step,max_m=error))
    ok('Finite differences',max(v['max_m'] for v in details)<1.e-8,max(v['max_m'] for v in details))
    # Compare same-node addition and one combined point. No file-system dependency.
    nodes=np.array([[4,4,5]]);P=np.array([[[2.,1.,0.],[3.,-1.,2.],[0.,1.,2.]]])
    index=np.array([[1,3]]);d=np.array([[.1,.01]])
    y=lib.batch(nodes,P,index,d,jacobian=True)
    z=lib.batch(nodes[:,1:],np.stack((P[:,:2].sum(1),P[:,2]),axis=1),index,d,jacobian=True)
    ok('Same-node addition',max(abs(a-b).max() for a,b in zip(y,z))<1.e-15)
    # Separate the approximate operator from the validation solve.
    a,trace=fit(x,I,S,F,W,2)
    pred=a.batch(nodes,P,index,d,jacobian=True)
    ok('Fit without FE directions',trace['basis_rank']==20 and max(abs(v-t).max() for v,t in zip(y,pred))<1.e-8)
    assert_fresh(out)
    table(out/'checks.csv',test);table(out/'finite.csv',details)
    provenance(out/'environment.json',[__file__,ROOT/'joint.py',ENGINE/'joint_load.py',ENGINE/'output_space.py'])
    print(len(test),len(details),max(v['max_m'] for v in details))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    main(p.parse_args().out)

