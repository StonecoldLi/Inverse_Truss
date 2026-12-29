"""Compare the CLI and array entry point with complete reassembly, derivatives and the integer check."""
from common import ROOT,INPUT,Path,assert_fresh,argparse,read,table,np
import sys,json,copy
sys.path.insert(0,str(ROOT))
import catalog_load as app
import joint
from verify_outputs import run as certificate,Q

def run(out):
    assert_fresh(out);items=[];shared={}
    q=joint.sample()
    dup=copy.deepcopy(q['queries'][1]);dup['name']='coincident'
    dup['points']=[[127,31.,6.,-112.],[127,11.,-4.,66.]]
    q['queries'].append(dup)
    for g,src,request in [('G49',INPUT/'examples/G49_6.json',q),
      ('G106',INPUT/'examples/G106_2.json',json.loads((INPUT/'examples/G106_request.json').read_bytes()))]:
        old=out/(g+'_ref')
        joint.run(src,request,old,True,True)
        with np.load(old/'readings_SI.npz') as z:target=z['reassembled']
        deriv=np.asarray([float(k['FE_derivative_m']) for k in read(old/'derivatives.csv')])
        for how in ['auto','loads','stations','cache']:
            root=out/(g+'_'+how)
            r=app.run(src,request,root,how,True)
            with np.load(root/'readings_SI.npz') as z:delta=abs(z['displacements']-target).max(axis=(1,2))
            J=abs(np.asarray([float(k['derivative_m']) for k in read(root/'derivatives.csv')])-deriv).max()
            choice=r['method']
            expect='stations' if g=='G49' else 'loads'
            if how=='auto':assert choice==expect
            dec=out/(g+'_'+how+'_checked')
            ans=certificate(src,root,dec,Q('0.01'),_cache=shared)
            a=read(dec/'decisions.csv')
            assert all(x['absolute']=='pass' and x['relative'] in ('pass','weak') for x in a)
            assert max(max(delta),J)<1.e-11
            items.append(dict(g=g,method=how,used=choice,u0=delta[0],du=delta[1],u1=delta[2],J=J,
                 n=len(a),weak=sum(v['relative']=='weak' for v in a),rhs=r['right_hand_sides']))
    # Invalid candidate and nonfinite load must be rejected before solving a reduced problem.
    case=app.parse(src);I,S,F,w,parts=app.build(case,request);s=app.system(case.x)
    lib=app.LoadTable(case.x,(*s,app.factor(s[-1])),I,S,F,w,'cache')
    c,idx,d,gravity=parts[0][1]
    def error(*p):
        try:lib.batch(*p)
        except ValueError:return True
        return False
    assert error(c,np.zeros_like(idx),d,gravity)
    assert error(np.full_like(c,np.nan),idx,d,gravity)
    assert error(c,idx,np.ones_like(d),gravity)
    assert error(c,idx,d,np.ones(len(idx)))
    assert not lib.ready.any()
    v=lib.batch(np.zeros_like(c),idx,d)
    assert not lib.ready.any() and all((u==0.).all() for u in v)
    table(out/'checks.csv',items)
    print(len(items),'calculations;',sum(q['n'] for q in items),'field and derivative checks.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)

