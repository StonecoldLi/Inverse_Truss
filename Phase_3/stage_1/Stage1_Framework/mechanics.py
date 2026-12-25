"""Independent paired-member algebra and physical sensor transfer. No model selection."""
from scipy.sparse.linalg import spsolve
def audit_physical(g,x,reg,station,Q,N):
    xyz=reg['xyz_m'];b=reg['connectivity'];n=len(b);nn=len(xyz)
    # Canonical reference uses the registered physical coordinates, not observed deformations.
    def tag(pt):return tuple(map(float,pt))
    def edge(points,branch):return tuple(sorted([tag(points[v]) for v in branch]))
    nodes=list(map(tag,xyz));edges=[edge(xyz,v) for v in b]
    assert len(set(nodes))==nn and len(set(edges))==n
    r=np.random.default_rng(51501+int(g))
    pn=r.permutation(nn);pm=r.permutation(n)
    xx=xyz[pn];bb=np.argsort(pn)[b[pm,::-1]]
    lookup={tag(v):i for i,v in enumerate(xx)}
    elook={edge(xx,e):i for i,e in enumerate(bb)}
    recoverN=np.array([pn[lookup[key]] for key in nodes])
    recoverM=np.array([pm[elook[key]] for key in edges])
    assert np.array_equal(recoverN,np.arange(nn)) and np.array_equal(recoverM,np.arange(n))
    fixed=[];zmap={k:i for i,k in enumerate(reg['node_ids'])}
    def fmt(node):return '|'.join(format(q,'.17g') for q in node)
    pm_restore=np.argsort(pm)
    for item in station:
        slot=int(item['slot'])
        if item['kind']=='axial':
            j=elook[edges[slot]]
            e=pm[j]
            assert e==slot and {item['end1'],item['end2']}==set(reg['node_ids'][b[e]])
            t=Q[pm[j],pm][pm_restore,None]*N[pm][pm_restore]
            assert np.array_equal(t,Q[slot,:,None]*N)
            first,last=edges[e]
            left,right=bb[j]
            v=xx[right]-xx[left];v0=xyz[b[e,1]]-xyz[b[e,0]]
            assert np.array_equal(v,-v0)
        else:
            j=zmap[item['id']]
            first=nodes[j];last=()
            assert pn[lookup[first]]==j and x['nodes'][slot]==item['id']
        fixed.append(dict(g=g,condition=item['condition'],rank=item['rank'],kind=item['kind'],registered=item['id'],
            key_a_m=fmt(first),key_b_m=fmt(last),moved=1))
    # Re-design from scratch after counterfactual storage permutation. For random selection and
    # near/exact ties re-drawing on the new sequence can pick different physical members.
    w=class_prior(x['role'])
    p=int(x['p'])
    E=np.square(Q);E*=(np.sum(N*N,axis=1)/50)*(.25/(1-.25*x['rho']))**2
    neo=E[::-1,::-1];z=matrix(x)[::-1,::-1]
    ray=np.random.default_rng([50511,int(g)]).permutation(n)[:p]
    ax=n-1-np.array(greedy(neo,w[::-1],2*p)[0])
    nz=len(z)
    mix=np.array(greedy(np.vstack((z,neo)),w[::-1],2*p)[0])
    orig=np.where(mix<nz,nz-1-mix,nz+n-1-(mix-nz))
    out=[]
    for method,ids in [('axRandom',nz+n-1-ray),('axGain',nz+ax[:p]),('axGain2',nz+ax),
                       ('mixGain',orig[:p]),('mixGain2',orig)]:
        a=np.array([int(v['slot'])+(nz if v['kind']=='axial' else 0) for v in station if v['condition']==method])
        assert len(a)==len(ids)
        out.append(dict(g=g,condition=method,budget=len(a),set_changed=len(set(a)-set(ids)),rank_changed=int(sum(a!=ids))))
    return fixed,out
def pair_solve(g,x,reg,targets):
    # Build the reduced displacement map twice: direct FE and a rank-two update.
    ij=reg['connectivity']
    xyz=reg['xyz_m'];free=reg['free']
    length=reg['length_m'];u=(xyz[ij[:,1]]-xyz[ij[:,0]])/length[:,None]
    m=len(ij);L=length[:,None]
    b=csr_matrix((np.c_[-u,u].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
    k=reg['E_Pa']*reg['area_m2']/length
    F=reg['force'].reshape(2,-1).T[free]
    K=(b.T@diags(k)@b).tocsc();fac=splu(K)
    base=fac.solve(F)
    nodes={v:i for i,v in enumerate(reg['node_ids'])}
    iz=np.searchsorted(free,[3*nodes[v]+2 for v in x['nodes']])
    m2i={v:i for i,v in enumerate(x['ids'])}
    to_obs=lambda v:(1000*v[iz],1e6*(b@v)/L)
    answers=[];checks=[]
    for q in targets:
        pair=np.array([m2i[q[v]] for v in ('member','member2')])
        r=np.array([float(q[v]) for v in ('d','d2')])
        assert len(set(pair))==2 and r.min()>.00001 and r.max()<1
        def direct(y):
            stiffness=k.copy()
            stiffness[pair]*=1-y
            M=(b.T@diags(stiffness)@b).tocsc()
            sol=spsolve(M,F,use_umfpack=False)
            assert max(np.linalg.norm(M@sol-F,axis=0)/np.linalg.norm(F,axis=0))<1e-8
            return sol-base
        def reduced(idx,y):
            V=b[idx].toarray()
            U=fac.solve(V.T)
            S=V@U
            B=V@base
            W=np.diag(k[idx]*y)
            temp=np.eye(2)-W@S
            a=np.linalg.solve(temp,W@B)
            curve=U@a
            grads=[]
            for h in [0,1]:
                right=np.zeros_like(B)
                right[h]=k[idx[h]]*(B+S@a)[h]
                grads.append(U@np.linalg.solve(temp,right))
            return curve,grads
        low,grad=reduced(pair,r)
        rev,g_rev=reduced(pair[::-1],r[::-1])
        assert max(abs(low-rev).ravel())<1.e-10 and all(np.max(abs(grad[j]-g_rev[1-j]))<1.e-10 for j in range(2))
        exact=direct(r)
        Z,S=to_obs(exact)
        answers.append((q,Z,S))
        z,e=to_obs(exact-low)
        for j in (0,1):
            eps=1.e-5*np.eye(2)[j]
            approx=(direct(r+eps)-direct(r-eps))/(2.e-5)
            dz,de=to_obs(approx-grad[j])
            for h,ld in enumerate(('C06','WX')):
                a1,a2,a3,a4=[float(np.max(abs(x0[:,h]))) for x0 in (z,e,dz,de)]
                checks.append(dict(g=g,row=q['row'],member=q['member'],member2=q['member2'],d=q['d'],d2=q['d2'],
                    load=ld,variable=j+1,Z_mm=a1,strain_ue=a2,dZ_mm=a3,dE_ue=a4,
                    ok=int(a1<1e-6 and a2<1e-4 and a3<1.e-3 and a4<1.e-2)))
    return answers,checks

def alternatives(g,x,Q,N,answers,stations,order):
    m=len(N);p=int(x['p']);n=len(x['nodes'])
    designs=defaultdict(lambda:[[],[]])
    for st in stations:designs[st['condition']][int(st['kind']=='axial')].append(int(st['slot']))
    designs.update(geo10=[range(p),[]],gain10=[order['gain'][:p],[]],geo100=[range(n),[]],fix01=[range(p),[]],
        axFull=[[],range(m)],bothFull=[range(n),range(m)])
    result=[]
    for method,(u,j) in designs.items():
        u=np.array(list(u),int);j=np.array(list(j),int)
        s=np.full(2,.01) if method=='fix01' else x['sigma']
        Z=x['T'][:,u,:]/(np.sqrt(2)*s)
        E=Q[j] if len(j)<m else Q
        nf=N/np.sqrt(50)
        a=np.einsum('ijk,ijk->i',Z,Z)+np.einsum('ij,ij->j',E,E)*np.sum(nf**2,axis=1)
        cap=.8/(1-.8*x['rho'])
        for q,z0,e0 in answers:
            z=z0[u]/(np.sqrt(2)*s)
            e=e0[j]/np.sqrt(50.)
            dot=np.einsum('ijk,jk->i',Z,z)+np.sum(nf*(E.T@e),axis=1)
            coef=np.divide(dot,a,out=np.zeros_like(a),where=a>0).clip(0,cap)
            D0=math.hypot(np.linalg.norm(z),np.linalg.norm(e))
            dist=D0**2+coef*(a*coef-2*dot)
            i=int(np.argmin(dist))
            rod=x['ids'][i]
            D1=math.hypot(np.linalg.norm(z-Z[i]*coef[i]),np.linalg.norm(e-E[:,i,None]*nf[i]*coef[i]))
            assert D1<=D0+1.e-7
            result.append(dict(condition=method,g=g,row=q['row'],member=q['member'],member2=q['member2'],d=q['d'],d2=q['d2'],
                D0=D0,D_single=D1,closest=rod,closest_rate=coef[i]/(1+coef[i]*x['rho'][i]),
                one_of_two=int(rod in {q['member'],q['member2']}),simple_error=.5*math.erfc(D1/math.sqrt(8))))
        del Z,E
    return result
def do_mechanics():
    assert sha(X/'proposal.csv')==json.loads((X/'submitted.json').read_bytes())['sha256']
    targets=[v for v in rows(A/'truth.csv') if v['scope']=='pair']
    S=rows(X/'stations.csv');allorder=positions()
    assert len(targets)==120
    ids=[];redesign=[];checks=[];results=[];cost=[]
    for g in graphs:
        now_ms=tms()
        x=nominal(g)
        with np.load(C/f'registry/{g}.npz',allow_pickle=False) as f:
            reg={k:f[k] for k in ['connectivity','xyz_m','node_ids','free','length_m','E_Pa','area_m2','force']}
        Q,N,_,_,_=build(g,x)
        sub=[v for v in S if v['g']==g]
        a,b=audit_physical(g,x,reg,sub,Q,N)
        ids.extend(a);redesign.extend(b)
        t1=tms()
        curve,compare=pair_solve(g,x,reg,[v for v in targets if v['g']==g])
        checks.extend(compare)
        t2=tms()
        results.extend(alternatives(g,x,Q,N,curve,sub,allorder[g]))
        cost.append(dict(g=g,build_check_ms=t1-now_ms,dual_ms=t2-t1,alternatives_ms=tms()-t2))
        del Q,curve,x
        if int(g)%5==4:print('checks',g,len(checks),flush=True)
    assert len(ids)==len(S) and len(checks)==480 and len(results)==14*120
    table(R/'pair_finite_element.csv',checks)
    table(R/'pair_distances.csv',results)
    table(X/'physical_sites.csv',ids)
    table(X/'rebuild_by_storage_order.csv',redesign)
    table(log/'cost.csv',cost)
    summ=[]
    for k in dict.fromkeys(v['condition'] for v in results):
        a=[v for v in results if v['condition']==k]
        summ.append(dict(condition=k,total=len(a),healthy_lt1=sum(v['D0']<1 for v in a),
            single_lt1=sum(v['D_single']<1 for v in a),near_true=sum(v['one_of_two'] for v in a),
            median_healthy=np.median([v['D0'] for v in a]),median_single=np.median([v['D_single'] for v in a])))
    table(R/'pair_summary.csv',summ)
    stat=dict(plan=sha(R/'checks_plan.md'),physical_sites_checked=len(ids),rods_reordered=sum(int(v['members']) for v in split.values()),
        gradient_rows=len(checks),passed=sum(v['ok'] for v in checks),pair_states=len(targets),swap=len(targets),
        **{'max_'+k:max(v[k] for v in checks) for k in ['Z_mm','strain_ue','dZ_mm','dE_ue']})
    dump(R/'mechanics.json',stat)
    print(stat)
