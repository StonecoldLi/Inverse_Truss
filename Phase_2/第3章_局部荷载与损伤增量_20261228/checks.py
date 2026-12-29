"""Independent regression checks for the forward CLI and repeated-query API."""
from pathlib import Path
import os,sys,json,argparse,copy,tempfile,csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'solver'))
from core import exact,system,norm,relative,jread,table,np,read,load,sha
from model_io import parse,decode
from query import run,write,specified
from repeat import Library,Measurement,SingleCatalog
from reanalysis import refactor_change
def verify_examples():
    for item in read(ROOT/'inputs/examples/index.csv'):
        p=ROOT/'inputs/examples'/(item['name']+'.json');assert p.is_file()
        assert sha(p)==item['sha'];x=parse(p)
        assert len(x.names)==int(item['loads'])
def demo(out=None):
    log=[]
    def success(n,v=None):log.append(dict(test=n,result='OK',value='' if v is None else v));print('ok',n,v if v is not None else '')
    assert __debug__
    g=ROOT/'inputs/examples';verify_examples();success('Examples round-trip and checksums')
    base=parse(g/'G49_6.json');src=g/'G49_6.json'
    X=base.x;F=base.C@X['F'];mids=base.ids['member_ids'];nids=base.ids['node_ids']
    r=run(base,[(1743,.0001)],refine=True,jacobian=True,verify=True)
    s=np.where(X['free']==3*np.where(nids==127)[0][0]+2)[0][0]
    u=r['delta'][0][0,s]*1e6
    assert abs(u+.55557589951)<1e-7
    success('G49 node 127 C06 M in micrometres',u)
    uid={int(n):i for i,n in enumerate(nids)}
    # Independent dense reconstruction for G108, with explicit original numbering.
    obj=jread(g/'G108_2.json');r0=run(decode(obj),[(29,.25)],refine=True,verify=True,jacobian=True)
    def full_dense(data,member,drop):
        # No calls to the shared geometry, stiffness, or force routines.
        nd={n[0]:i for i,n in enumerate(data['nodes'])};coords=np.array([n[1:4] for n in data['nodes']])
        fix=np.asarray([n[4:] for n in data['nodes']]).ravel().astype(bool)
        size=len(fix);K=np.zeros((size,size));forces=np.zeros((len(data['loads']),size))
        rows=[]
        for mid,a,b,E,A,role in data['bars']:
            ab=coords[nd[b]]-coords[nd[a]];length=np.sqrt(sum(ab**2))
            coeff=(1-drop if mid==member else 1)*E*A/length
            W=np.zeros(size);W[nd[a]*3:nd[a]*3+3]=-ab/length;W[nd[b]*3:nd[b]*3+3]=ab/length
            K+=np.outer(W,W)*coeff;rows.append(W*coeff)
        for i,terms in enumerate(data['loads']):
            for n,fx,fy,fz in terms:forces[i,3*nd[n]:3*nd[n]+3]=[fx,fy,fz]
        forces=np.array(data['coefficients'])@forces
        U=np.zeros_like(forces);U[:,~fix]=np.linalg.solve(K[~fix][:,~fix],forces[:,~fix].T).T
        return [U[:,~fix],U@np.stack(rows).T,(U@K.T-forces)[:,fix]]
    err=max(relative(a,b) for a,b in zip(full_dense(obj,29,.25),r0['Y']))
    assert err<1e-8;success('G108 independent dense totals relative error',err)
    assert abs(norm(r0['delta'][2][0])-7.698720505056942e-5)<1e-12
    success('G108 refined R norm in N',norm(r0['delta'][2][0]))
    # Inject nonconsecutive IDs and reverse node and member order and every bar orientation.
    dat=jread(src);nmap={t[0]:1031+17*t[0] for t in dat['nodes']};mmap={t[0]:2*t[0]+7203 for t in dat['bars']}
    for a in dat['nodes']:a[0]=nmap[a[0]]
    for a in dat['bars']:a[:3]=[mmap[a[0]],nmap[a[2]],nmap[a[1]]]
    for lst in dat['loads']:
        for a in lst:a[0]=nmap[a[0]]
    dat['nodes'].reverse();dat['bars'].reverse()
    for mode in ('M','G'):
        changes=[(1743,.1),(1742,.06)]
        left=run(base,changes,mode=mode,verify=True,refine=True,jacobian=True)
        right=run(decode(dat),[(mmap[i],d) for i,d in changes],mode=mode,verify=True,refine=True,jacobian=True)
        def remap(v,x,typ,reverse):
            if typ==1:return v[...,::-1] if reverse else v
            a=np.zeros((*v.shape[:-1],x['xyz_m'].size))
            a[...,x['free'] if typ==0 else x['fixed']]=v
            a=a.reshape(*v.shape[:-1],-1,3)
            return a[...,::-1,:] if reverse else a
        for key in ['Y','delta','deriv']:
            e=max(relative(remap(a,base.x,t,False),remap(b,right['case'].x,t,True)) for t,(a,b) in enumerate(zip(left[key],right[key])))
            assert e<1e-8,(key,mode,e)
            success(mode+' renumber/reverse '+key,e)
        # Perturb one state parameter in two independently assembled problems.
        vec=[]
        for h in [-.0001,.0001]:
            state,I,d,DF,_,_=specified(base,[(1743,.1+h),(1742,.06)],mode)
            delta=run(base,[(1743,.1+h),(1742,.06)],mode,verify=True)['increment_reference']
            vec.append(delta)
        err=max(relative((v-u)/.0002,j[0]) for u,v,j in zip(*vec,left['deriv']))
        assert err<1e-6,err;success(mode+' reassembled central difference',err)
    # Coordinates and exact order, including constrained nodal loading.
    x=base.x;Y,sy=exact(x,F,True);S=np.array([s,0,1,2,6,9]);I=np.array([1742,1741])
    lib=Library(x,sy,Y,I,S);full=Library(x,sy,Y,I,full=True)
    V=lib.for_members(np.array([I]),np.array([[.1,.06]]))[0]
    T=full.for_members(np.array([I]),np.array([[.1,.06]]))
    q=refactor_change(x,F,*sy[:3],Y,I,np.array([.1,.06]))[0]
    err=max([relative(V,q[0][:,S])]+[relative(v[0],u) for u,v in zip(q,T)])
    assert err<1.e-10;success('Prescribed two-member compact and full updates',err)
    obs=Measurement(x,sy[-1],S)
    J=np.array([0,len(nids)-1,uid[127]])
    G=np.array([[1.,2.,3.],[6.,-4.,-8.],[555.,0.,-970.]])
    rows=np.zeros((len(J),3*len(nids)));rows.reshape(len(J),-1,3)[np.arange(len(J)),J]=G
    err=max(abs(obs.point(J,G)-exact(x,rows)[0][:,S]).ravel())
    assert err<1.e-12;success('Point forces in metres',err)
    # Public CSV export/NPZ agreement.
    with tempfile.TemporaryDirectory(dir=out if out else None) as d:
        p=Path(d)/'case';summary=write(p,src,r)
        packed=load(p/'fields_SI.npz');assert packed['du_dd'].shape[0]==1
        z=next(r for r in read(p/'nodes.csv') if r['node']=='127' and r['load']=='C06')
        assert abs(float(z['duz_mm'])*1000-u)<1e-11
        assert len(read(p/'envelopes.csv'))==2*len(mids)
        success('Exported station and member identifiers')
    # Guard mode includes safe fallback on inconclusive weak-increment estimates.
    tmp=run(base,[(1743,.0001)],method='guard',steps=1,verify=True)
    assert tmp['info']['used']=='fe' and tmp['info']['refined'] and 'fallback' in tmp['info']
    success('Guard falls back to refined FE on insufficient bounds')
    # Control loss & independent decision using intervals.
    c=parse(g/'G26_30.json')
    a=run(c,method='band',steps=1,verify=True);i=np.where(c.ids['member_ids']==21)[0][0]
    h=a['Y'][1][:,i].argmin();j=a['reference'][1][:,i].argmin()
    assert c.names[h]=='C07' and c.names[j]=='C05'
    success('Pressure-control counterexample in N',a['reference'][1][h,i]-a['reference'][1][j,i])
    for steps in [1,4]:
        v=run(c,method='guard',steps=steps,verify=True)
        if steps==4:assert v['info']['used']=='guard'
        if v['member_cap'] is not None:
            miss=(abs(v['Y'][1]-v['reference'][1])>v['member_cap'])
            assert not miss.any()
        success('Total guard '+str(steps),v['info']['used'])
    def reject(name,f):
        try:f()
        except (ValueError,RuntimeError):success(name);return
        raise AssertionError(name)
    for name,changes in [('Missing member',[(77001,.01)]),('Duplicate',[(1,.03),(1,.2)]),('Removed',[(3,1.)]),('Nonfinite',[(1,float('nan'))])]:
        reject('Reject '+name,lambda:run(base,changes))
    reject('Reject uncalibrated self weight',lambda:run(decode(obj),[(29,.1)],mode='G'))
    reject('Reject duplicate candidate',lambda:lib.batch(np.array([[0,0]]),np.array([[.1,.11]])))
    bad=copy.deepcopy(obj);bad['nodes'][1][0]=bad['nodes'][0][0]
    reject('Reject duplicate node ID',lambda:decode(bad))
    bad=copy.deepcopy(obj);bad['units']='mm,kN';reject('Reject units',lambda:decode(bad))
    bad=copy.deepcopy(obj);bad['loads'][0].append(bad['loads'][0][0]);reject('Reject duplicate force',lambda:decode(bad))
    from endpoint import modes
    gx=parse(g/'G49_6.json')
    m=modes(gx.x);s0=modes(gx.x,True)
    assert len(m.bars)==len(set(m.nodes))==56 and len(s0.bars)==20 and set(s0.bars)==set(m.bars[m.both])
    assert set(m.bars[m.nodes==1])=={3}
    success('Geometry and direction ranks',len(m.bars))
    fx=gx.C@gx.x['F'];y,t=exact(gx.x,fx,True)
    d=np.linspace(.0001,.25,len(m.bars))
    fn,ul,jj=m.fixed(fx,d)
    u=m.assemble(ul,len(gx.x['xyz_m']))
    du,dn,dr=refactor_change(gx.x,fx,*t[:3],y,m.bars,d)[0]
    assert abs(u[:,gx.x['free']]-du).max()<1.e-12 and max(abs(dn).max(),abs(dr).max())<1.e-6
    assert abs(fn-y[1][:,m.bars]).max()<1.e-6
    success('Unequal changes on 56 qualifying members',abs(du-u[:,gx.x['free']]).max())
    assert abs(jj-(m.fixed(fx,d+1.e-6)[1]-m.fixed(fx,d-1.e-6)[1])/2.e-6).max()<1.e-12
    success('Derivative at unequal local changes')
    moved=gx.x['xyz_m'].copy();moved[1,0]+=.001
    ends=gx.x['connectivity'];length=norm(moved[ends[:,0]]-moved[ends[:,1]],axis=1)
    assert 3 not in modes(dict(gx.x,xyz_m=moved,length_m=length)).bars
    success('Geometry change invalidates local mode')
    reject('Invalid local drop',lambda:m.fixed(fx,1.))
    # A free point attached to 3 fixed anchors has 3 local modes on the same point.
    # This case checks simultaneous accumulation and the orientation sign.
    points=np.vstack([np.eye(3),np.zeros(3)])
    z=dict(xyz_m=points,fixed=np.arange(9),free=np.arange(9,12),connectivity=np.array([[0,3],[3,1],[2,3]]),
           area_m2=np.ones(3),length_m=np.ones(3),E_Pa=np.array([1.,2.,4.]),F=np.eye(12)[-3:])
    zm=modes(z);f0,du0,_=zm.fixed(z['F'],.5)
    assert list(zm.nodes)==[3]*3 and np.array_equal(zm.assemble(du0,4)[:,9:],np.diag([1.,.5,.25]))
    success('Three contributions at one free node')
    print(len(log),'checks complete')
    if out:table(out/'checks.csv',log)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path)
    a=cli.parse_args()
    if a.out:a.out.mkdir(parents=True,exist_ok=False)
    demo(a.out)

