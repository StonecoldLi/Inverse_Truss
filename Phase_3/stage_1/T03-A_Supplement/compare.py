"""Independent readback, per-state Python sparse reassembly and observation reconciliation."""
import hashlib,re
import numpy as np
from numpy.linalg import norm
from scipy import sparse
from scipy.sparse.linalg import splu

def direct(x,member,d):
    # Fixed free set, two RHS. Same sparse construction order as T03-A/create.py.
    ij=x['connectivity'];L=x['length_m'];xyz=x['xyz_m']
    geom=xyz[ij[:,1]]-xyz[ij[:,0]]
    if np.max(abs(norm(geom,axis=1)-L))>=1e-11:raise ValueError('lengths')
    a=geom/L[:,None];m=len(L)
    B=sparse.csr_matrix((np.c_[-a,a].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),
        np.arange(0,6*m+1,6)),shape=(m,xyz.size))
    k=x['area_m2']*x['E_Pa']/L
    if d:k[x['member_ids'].tolist().index(member)]*=1-d
    free=x['free'];fixed=x['fixed']
    b=B[:,free];K=(b.T@sparse.diags(k)@b).tocsc()
    F=x['force'].reshape(2,-1).T
    U=np.zeros_like(F);U[free]=splu(K).solve(F[free])
    N=k[:,None]*(B@U)
    R=B.T@N-F
    if max(norm(R[free],axis=0)/norm(F[free],axis=0))>=1e-9:raise ValueError('force balance')
    return U,N,R[fixed]

def receipt(h,actions,data):
    r=h.obj('ansys/receipt.json')
    h.need(r['code']==0 and r['released'] and r['inputs']=={g:h.digest(h.rawfile(g)) for g in h.DESIGN}
        and r['raw']==h.inventory() and r['apdl']==hashlib.sha256(data).hexdigest()
        and r['generator']==h.digest(h.DECK) and r['executable']==h.EXE and r['protocol']==h.digest('protocol.md')
        and r['steps']==h.digest('ansys/steps.csv'),'solver binding')
    log=(h.JOB/'solve.out').read_text(encoding='latin1')
    h.need('2021 R2' in log and 'SINGLE PROCESS WITH SINGLE THREAD REQUESTED' in log
        and 'ANSYS RUN COMPLETED' in log and '*** ERROR ***' not in log and '*** FATAL ***' not in log
        and re.search(r'NUMBER OF ERROR +MESSAGES ENCOUNTERED= +0\b',log),'solver log')
    marks=list(re.finditer(r'(?m)^[ \t]*(DSTATIC|DSTATEND) (T03A_\S+)[ \t]*$',log))
    h.need([m.groups() for m in marks]==[(k,t['identity']) for t,_,_ in actions for k in ('DSTATIC','DSTATEND')],'case order')
    for i in range(0,len(marks),2):
        block=log[marks[i].end():marks[i+1].start()]
        h.need(block.count('FINISH SOLUTION PROCESSING')==block.count('EXIT THE ANSYS POST1 DATABASE PROCESSOR')==1,'missing result')
    expected={k+q['stage']+'.txt' for q,_,_ in actions for k in h.deck.ACTIVE}
    expected.update(k+q['step']+'.txt' for q,_,_ in actions for k in h.deck.FIELDS)
    h.need(len(expected)==144 and expected=={p.name.lower() for p in h.JOB.glob('*.txt')},'export inventory')
    return dict(seconds=r['seconds'],warnings=log.count('*** WARNING ***'),tables=len(expected),steps=len(marks)//2)

def reconcile(h,models,actions,data):
    need=h.need;T=h.T;deck=h.deck;J=h.JOB
    receipt_info=receipt(h,actions,data)
    split={q['g']:q for q in h.read(T/'split.csv')}
    coverage={q['g']:q for q in h.read(h.KR/'source_coverage.csv') if q['role']=='dev'}
    selection={(q['g'],q['member']):q for q in h.read(T/'private/selected.csv')}
    layout=h.read(T/'layout.csv')
    records=h.read(T/'private/cases.csv')
    offline={(q['g'],int(q['row'])):q for q in h.read(T/'checks/offline_only.csv')}
    ref={};seen={};zread={};mapping=[];rounds=[];measurements=[];diffs=[];vectors=[]
    for g,x in models.items():
        tag,member,role,_,_=h.DESIGN[g]
        s=selection[g,member]
        i=int(s['i'])
        need(split[g]['tag']==tag==coverage[g]['tag'] and split[g]['role']==s['pool']=='dev' and s['role']==role and
             x['member_ids'][i]==member and x['node_ids'][x['connectivity'][i]].tolist()==[s['endpoint_a'],s['endpoint_b']],'member identity')
        L=[v for v in layout if v['g']==g]
        need([int(r['slot']) for r in L]==x['pick'].tolist() and [r['node'] for r in L]==x['node_ids'][x['pick']].tolist()
             and all(r['axis']=='Z' and r['unit']=='mm' and int(r['rank'])==k+1 and int(r['dof'])==int(r['slot'])*3+2
                     for k,r in enumerate(L)),'physical measurement order')
        for d in (0.,.10,.25):ref[g,d]=direct(x,member,d)
    base={}
    for info,m,F in actions:
        g=info['g'];step=info['step'];st=info['stage'];ll=h.LOADS.index(info['load']);d=info['d'];x=models[g]
        if st not in seen:seen[st]=deck._active(J,m,st)
        nodes,bars,_,_=deck._definitions(m)
        def get(field,keys,width):return deck._table(J/(field+step+'.txt'),keys,width)
        need(np.array_equal(np.loadtxt(J/('index'+step+'.txt')),[1,1,1]),'set')
        actual=get('force',nodes,3).ravel()
        f_err=norm(actual-F)/norm(F)
        need(f_err<1e-11,'applied load')
        fixed=m['fixed'];free=m['free']
        U=get('u',nodes,3).ravel()
        need(max(abs(U[fixed]))<=1e-12,'constrained DOFs')
        N,raw=get('bar',bars,2).T
        R=get('rf',[(nodes[j//3],j%3+1) for j in fixed],1).ravel()
        ia,ib=m['edges'].T;xyz=m['xyz'];v=xyz[ib]-xyz[ia]
        du=U.reshape(-1,3)[ib]-U.reshape(-1,3)[ia]
        post=m['E']*m['A']*np.sum(v*du,1)/np.sum(v*v,1)
        recover=norm(post-N)/norm(N)
        need(recover<1.e-10,'force recovery')
        mapping.append(dict(**info,nodes=len(nodes),bars=len(bars),fixed=len(fixed),points=len(x['pick']),force_rel=f_err,
            force_abs_N=np.max(abs(actual-F)),recovery_rel=recover,max_fixed_m=max(abs(U[fixed]))))
        rounds.append(dict(**info,n=len(bars),native_f32=sum(raw==raw.astype('f4').astype('f8')),
            native_matches_rounded=sum(raw==N.astype('f4').astype('f8')),max_abs_N=max(abs(raw-N))))
        pu,pn,pr=[a[:,ll] for a in ref[g,d]];pick=x['pick']*3+2
        A=dict(u_m=U[free],N_rec_N=N,R_N=R,Z_pick_m=U[pick],N_raw_N=raw)
        B=dict(u_m=pu[free],N_rec_N=pn,R_N=pr,Z_pick_m=pu[pick],N_raw_N=pn)
        zread[g,d,ll]=U[pick]*1000
        if not d:base[g,ll]=A,B
        for field in A:
            for kind in (['total','increment'] if d else ['total']):
                a,b=A[field],B[field]
                if kind=='increment':
                    a=a-base[g,ll][0][field];b=b-base[g,ll][1][field]
                floor=0 if kind=='total' else (1.e-11 if field.endswith('_m') else 1.e-5)
                nr=norm(b);err=norm(a-b);tol=1.e-6*nr+floor
                measurements.append(dict(**info,kind=kind,field=field,count=len(a),scope='primary' if field in ('u_m','N_rec_N','R_N') else 'additional',
                    reference_norm=nr,error_norm=err,absolute_floor=floor,limit=tol,relative=err/nr if nr else '',max_abs=max(abs(a-b)),passed=int(err<=tol)))
        if d:
            for rank,(node,a,b) in enumerate(zip(x['node_ids'][x['pick']],A['Z_pick_m'],B['Z_pick_m'])):
                aa=base[g,ll][0]['Z_pick_m'][rank];bb=base[g,ll][1]['Z_pick_m'][rank]
                vectors.append(dict(**info,rank=rank+1,node=node,apdl_h_mm=aa*1000,python_h_mm=bb*1000,
                    apdl_m_mm=a*1000,python_m_mm=b*1000,apdl_delta_mm=(a-aa)*1000,python_delta_mm=(b-bb)*1000))
    for g,x in models.items():
        tag,member,role,im,ifx=h.DESIGN[g]
        def apdl(d):return np.column_stack([zread[g,d,ll] for ll in range(2)])
        def py(d):return ref[g,d][0][x['pick']*3+2]*1000
        ah=apdl(0.);ph=py(0.)
        sig=np.maximum(.01,.005*np.sqrt(np.mean((ref[g,0.][0][x['free'][x['free']%3==2]]*1000)**2,axis=0)))
        with np.load(T/'private/raw/visible'/(g+'.npz'),allow_pickle=False) as z:v=dict(z)
        with np.load(T/'replay'/(g+'.npz'),allow_pickle=False) as z:w=dict(z)
        need(set(w)=={'delta_mm','valid','sigma_mm'} and np.array_equal(w['valid'],v['base_valid']&v['current_valid'])
             and w['valid'].all() and np.array_equal(w['sigma_mm'],v['sigma']) and
             np.array_equal(w['delta_mm'],v['current']-v['baseline']),'replay packet')
        chosen=[q for q in records if q['g']==g and (q['kind']=='healthy' or
             q['kind']=='single' and q['member']==member and float(q['d']) in (.1,.25))]
        need(len(chosen)==28,'health and single records')
        for q in chosen:
            d=float(q['d']);j=int(q['row']);ns=q['noise'];p=len(x['pick'])
            need(q['loads']=='C06|W+X' and q['unit']=='mm' and q['tag']==tag,'load label')
            if d:need(j==(im if ns=='main' else ifx)[int(d==.25)],'planned row')
            s=sig if ns=='main' else np.full(2,.01)
            need(np.array_equal(v['sigma'][j],s),'full Z calibration')
            eps=np.random.default_rng([11,int(g),int(q['stream'])]).standard_normal((2,p,2))
            need(hashlib.sha256(eps.tobytes()).hexdigest()==q['innovation_id'] and
                 hashlib.sha256(v['baseline'][j].tobytes()).hexdigest()==q['baseline_id'],'noise identity')
            b=ph+s*eps[0];c=py(d)+s*eps[1]
            need(np.array_equal(b,v['baseline'][j]) and np.array_equal(c,v['current'][j]),'raw numerical equivalence')
            delta=py(d)-ph;external=apdl(d)-ah
            err=external-delta
            noisy=(apdl(d)+s*eps[1])-(ah+s*eps[0])
            audit=noisy-w['delta_mm'][j];scale=np.sqrt(2)*s
            true=norm(delta/scale)
            if d:need(abs(true-float(offline[g,j]['true_norm']))<1e-5,'signal scale')
            diffs.append(dict(g=g,tag=tag,member=q['member'],d=d,noise=ns,row=j,kind=q['kind'],points=p,
                sigma_C06_mm=s[0],sigma_WX_mm=s[1],python_signal_mm=norm(delta),mapdl_signal_mm=norm(external),
                increment_gap_mm=norm(err),max_component_gap_mm=np.max(abs(err)),D0_python=true,D0_mapdl=norm(external/scale),
                normalized_gap=norm(err/scale),normalized_noisy_gap=norm(audit/scale),max_noisy_gap_mm=np.max(abs(audit)),
                within_displacement_limit=int(all(norm(audit[:,k])<=1.e-8+1e-6*norm(delta[:,k]) for k in range(2)))))
    need(len(seen)==9 and len(diffs)==84 and len(measurements)==150,'denominators')
    metrics=[];bad=[r for r in measurements if not r['passed']]
    for kind in ('total','increment'):
        for field in A:
            vv=[r for r in measurements if r['kind']==kind and r['field']==field]
            metrics.append(dict(kind=kind,field=field,n=len(vv),passed=sum(r['passed'] for r in vv),
                max_error_norm=max(r['error_norm'] for r in vv),max_relative=max(r['relative'] for r in vv if r['relative']!=''),
                max_error_over_limit=max(r['error_norm']/r['limit'] for r in vv),max_abs_component=max(r['max_abs'] for r in vv)))
    h.dump('results/active.json',seen)
    for f,z in [('mapping',mapping),('rounding',rounds),('comparisons',measurements),('metrics',metrics),('channels_mm',vectors),('observations',diffs)]:
        h.emit('results/'+f+'.csv',z)
    h.emit('results/exceedances.csv',bad,list(measurements[0]))
    h.emit('results/same_member.csv',[r for r in diffs if r['kind']=='single'])
    prior=sum(any(q[k] for k in ('MAPDL_H_batch','MAPDL_H_close','MAPDL_H_T02A')) for q in coverage.values())
    need(prior==15 and all(not any(coverage[g][k] for k in ('MAPDL_H_batch','MAPDL_H_close','MAPDL_H_T02A')) for g in models)
        and sum(int(q['same_member_n']) for q in coverage.values())==0,'history coverage')
    summary=dict(**receipt_info,primary_exceed=sum(r['scope']=='primary' for r in bad),other_exceed=sum(r['scope']=='additional' for r in bad),
        graphs_before=prior,graphs_after=prior+3,matched_rods=3,matched_states=6,noise_rows=len(diffs),healthy_rows=72,
        rows_within_limit=sum(r['within_displacement_limit'] for r in diffs),max_force_rel=max(r['force_rel'] for r in mapping),
        native_count=sum(r['n'] for r in rounds),native_f32=sum(r['native_f32'] for r in rounds),
        native_matches_rounded=sum(r['native_matches_rounded'] for r in rounds),max_normalized_gap=max(r['normalized_gap'] for r in diffs))
    h.dump('results/summary.json',summary)
    return summary
