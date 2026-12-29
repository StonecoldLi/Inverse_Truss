"""Multi-load forward CLI. Nominal or known changes, original IDs on all public outputs."""
import argparse
from core import *
from model_io import parse,Case,LinearFE,require
from response import audit_response
from measures import numeric,pressure
from forward import array_csv
from reanalysis import Influence,ErrorBound,refactor_change,uplift,lower_bound
from bounded import prepare,graph_states,conditional,joint_check,total_bounds
from graph_filter import cycles,load_bank
from refine import IterativeAccuracy
BANDS=ROOT.parent/'results/bounded/bounded.json'
INITIAL=ROOT.parent/'results/fit/filters.json'
def specified(base,changes,mode):
    """Translate the externally numbered, known damaged members. No estimation."""
    ids=base.ids['member_ids'];pos={int(t):i for i,t in enumerate(ids)}
    require(mode in ('G','M'),'mode M or G')
    if mode=='G':require(bool(changes) and base.gravity is not None,'G requires membership and explicit bare-weight input')
    require(all(m in pos for m,d in changes),'Unknown original member number')
    I=np.array([pos[m] for m,d in changes],dtype=int)
    d=np.array([v for m,v in changes],dtype=float)
    require(len(set(I))==len(I) and np.all(np.isfinite(d)&(d>0.)&(d<1.)),'Supply distinct members and 0<d<1')
    x=base.x;A=x['area_m2'].copy();E=x['E_Pa'].copy();F=x['F'].copy();DF=np.zeros((len(base.names),F.shape[1]))
    gamma=np.zeros(len(DF));weight=None
    if mode=='G':
        gr=base.gravity;weight=gr['density_kg_m3'],gr['acceleration_m_s2']
        ix=base.basic.index(gr['basic']);gamma=base.C[:,ix]
        up=uplift(x,I,*weight)@d
        F[ix]+=up
        A[I]*=1.-d;DF=np.outer(gamma,up)
    elif len(I):E[I]*=1.-d
    cs=Case(dict(x,E_Pa=E,area_m2=A,F=F),base.ids,base.basic,base.names,base.C,base.desc,base.gravity,{})
    return cs,I,d,DF,gamma,weight
def energy_caps(op,out,mu,e):
    energy=norm(np.sqrt(op.k)[:,None]*(op.B@out[0].T),axis=0)
    eta=e/(1.-e)*energy
    nc=np.sqrt(abs(op.Bc).sum(axis=0).max()*abs(op.Bc).sum(axis=1).max())
    nb=np.sqrt(op.k.max())*eta
    return [eta/np.sqrt(mu),nb,nb*nc]
def assess_state(x,P,delta,base,W,F,DF,I,d,mu):
    sy=system(x)
    cap=total_bounds(x,sy,F+DF,P,mu*(1-max(d)))
    ic=ErrorBound(x,F,W.B,W.Bc,W.k,mu,base)
    b=ic.estimate(delta,I,d,DF)[:3]
    rel=conditional(delta,b)
    flags=np.ones(len(F),bool)
    for p,y,v,c,eps in zip(delta,base,b,rel,(1e-12,1e-6,1e-6)):
        # For weak channels retain the absolute check. Otherwise use both.
        weak=norm(p,axis=1)+v<=np.maximum(1.e-9*norm(y,axis=1),eps)
        flags&=(v<=eps)&(weak|(c<=1.e-7))
    return cap,b,flags

def run(base,changes=(),mode='M',method='fe',steps=2,verify=False,refine=False,jacobian=False):
    require(method in ('fe','band','guard','probe'),'Unknown method')
    require(steps in (1,2,4),'Use 1, 2 or 4 stationary corrections')
    require(not (method=='probe' and changes),'Probe mode is for grids with unchanged stiffness')
    require(not jacobian or len(changes)>0,'Specify at least one member for derivatives')
    require(not refine or (method=='fe' and changes),'Refinement applies to FE increments')
    case,I,d,DF,gamma,weight=specified(base,changes,mode)
    x=base.x;F=base.C@x['F']
    Y0=None;delta=None;deriv=None;post=None;db=None;ref=None;direct=None;member_cap=None
    info=dict(requested=method,used=method,mode=mode if len(I) else 'H',steps=steps if method!='fe' else None,
              change=[[int(i),float(k)] for i,k in changes],refined=False,verified=verify)
    when=None;guard=method=='guard'
    if method in ('band','guard','probe'):
        try:
            if method=='probe':
                from enrich import probebasis
                op=probebasis(x)
                wt=load_bank(INITIAL)[24];h={'rank':op.dim}
            else:
                rec=jread(BANDS);wt=rec['weights']
                require(rec['weights_bern_abs']<.005 and len(wt)==24,'Recheck filter file')
                op,h=prepare(x,rec['cut'],verify=guard)
            info['setup']=h
            if len(I):
                ic=next(graph_states(op,F,I,wt,(steps,),weight))[1];Y0=ic.Y
                delta=ic.delta(I,d,gamma)
                Y=[y+a for y,a in zip(Y0,delta)]
            else:Y=next(cycles(op,F,wt,(steps,)))[1]
            if guard:
                _,mu,_=lower_bound(op.K);info['mu_N_m']=mu
                if len(I):
                    post,db,flags=assess_state(case.x,Y,delta,Y0,ic,F,DF,I,d,mu)
                else:
                    flags=np.ones(len(F),bool)
                    r=total_bounds(x,op.sy,F,Y,mu)
                    E=energy_caps(op,Y,mu,.005**steps)
                    post=[np.minimum(a,b) for a,b in zip(r,E)]
                    # Both displacement caps come from energy caps / sqrt(mu).
                    # The additional allowance reproduces the control audit.
                    member_cap=post[0][:,None]*np.sqrt(mu*op.k)[None,:]
                    member_cap+=np.maximum(1.e-6,1.e-10*abs(Y[1]).max(axis=0))
                hit=joint_check(Y,post).all(axis=1)
                info['precheck']=dict(total_ok=int(sum(hit)),delta_ok=int(sum(flags)) if len(I) else None,
                      n=len(F),insufficient=[key for key,m in zip(base.names,hit&flags) if not m],
                      pre_caps=[v.tolist() for v in post],delta_caps=[v.tolist() for v in db] if db is not None else None)
                if not np.all(hit&flags):when='Residual or energy estimate insufficient'
        except (ValueError,RuntimeError,np.linalg.LinAlgError,sp.linalg.ArpackNoConvergence) as ex:
            if not guard:raise
            when='Check did not complete: '+str(ex)
    if method=='fe' or when:
        info['used']='fe'
        if when:info['fallback']=when
        post=None;db=None;member_cap=None
        if len(I):
            ic=Influence(x,F,I,weight=weight);Y0=ic.Y
            delta=ic.delta(I,d,gamma)
            if refine or guard:
                it=IterativeAccuracy(ic);delta,r0,rD=it.delta(I,d,gamma,delta,DF)
                info.update(refined=True,residual0_N=r0,residual_change_N=rD)
            Y=[y+a for y,a in zip(Y0,delta)]
        else:Y=combine(base.C,LinearFE(x).solve(x['F']))
    if jacobian:
        if info['refined']:
            from sensitivity import refined_gradient
            deriv=refined_gradient(it,I,d,gamma,delta)
            info['sensitivity']='analytical derivative per unit drop, iteratively refined residuals'
        else:
            deriv=ic.jacobian(I,d,gamma)
            info['sensitivity']='analytical derivative per unit drop at given state, double precision. In band mode: fixed approximate inverse.'
    if verify:
        if len(I):
            truth,sy=exact(x,F,True)
            direct,ref,_=refactor_change(x,F,*sy[:3],truth,I,d,DF)
        else:ref=exact(case.x,F)
    audit=audit_response(case,Y,'fe' if info['used']=='fe' else info['used'])
    audit['priority'][I]=True
    return dict(case=case,info=info,Y=Y,delta=delta,deriv=deriv,audit=audit,reference=ref,increment_reference=direct,
               total_bound=post,delta_bound=db,member_cap=member_cap,force=F+DF,order=I)
def write(out,src,result):
    case=result['case'];x=case.x;meta0=result['info'];audit=result['audit'];A=audit['cases']
    nid=case.ids['node_ids'];mid=case.ids['member_ids'];f=x['free'];c=x['fixed'];keys=case.names
    U,N,R=result['Y'];D=result['delta'];jac=result['deriv'];T=result['reference']
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),'Choose a fresh --out directory')
    out.mkdir(parents=True,exist_ok=True)
    ref=result['increment_reference']
    if T is not None:
        metrics=numeric(T,[U,N,R])
        for k in ('u','N','R','E','joint','u_r2','N_r2','R_r2'):A['err_'+k]=metrics[k]
        A['under_kN']=np.array([pressure(u,v)[2][0] for u,v in zip(T[1],N)])
    if D is not None:
        for i,q in enumerate('uNR'):
            A['delta_norm_'+q]=norm(D[i],axis=1)
            if ref is not None:
                err=norm(ref[i]-D[i],axis=1);den=norm(ref[i],axis=1)
                A['delta_abs_'+q]=err
                A['delta_rel_'+q]=np.divide(err,den,out=np.full_like(err,np.nan),where=den>0)
                A['delta_ref_'+q]=den
    for k in ('total_bound','delta_bound'):
        if result[k] is not None:
            for q,b in zip('uNR',result[k]):A[k+'_'+q]=b
    def flags(j):
        why=[]
        if audit['approximate']:why.append('APPROXIMATE_CHECK_CRITICAL')
        if 'fallback' in meta0:why.append('FE_FALLBACK')
        if A['active_nodes'][j]<=4:why.append('LOCAL_OR_ZERO')
        if A['free_force_N'][j]<=1.e-6:why.append('NO_FREE_FORCE')
        if A['peak_ties'][j]>1:why.append('PEAK_TIE')
        if max(A['residual_direct'][j],A['residual_recovered'][j])>1.e-6:why.append('RESIDUAL')
        if T is not None and not A['err_joint'][j]:why.append('TOTAL_MISS_OR_UNDEFINED')
        if D is not None and ref is not None:
            for i,q in enumerate('uNR'):
                e=A['delta_abs_'+q][j];size=A['delta_ref_'+q][j]
                limit=(1.e-12,1.e-6,1.e-6)[i]
                if size<=max(1.e-9*norm(T[i][j]-ref[i][j]),limit):why.append('WEAK_'+q)
                elif e/size>1.e-7:why.append('CHECK_DELTA_'+q)
                if e>limit:why.append('ABS_DELTA_'+q)
        return '|'.join(why)
    array_csv(out/'cases.csv',['load',*A,'review'],([k,*[w[j] for w in A.values()],flags(j)] for j,k in enumerate(keys)))


    payload=dict(u=U,N=N,R=R,free=f,fixed=c,node_ids=nid,member_ids=mid,load=np.array(keys),F=result['force'])
    if D is not None:payload.update(du=D[0],dN=D[1],dR=D[2])
    if jac is not None:
        payload.update(du_dd=jac[0],dN_dd=jac[1],dR_dd=jac[2],requested_members=mid[result['order']])
    np.savez_compressed(out/'fields_SI.npz',**payload)
    def nodal(u):
        z=np.zeros((len(keys),x['xyz_m'].size));z[:,f]=u
        return z.reshape(len(keys),len(nid),3)*1000.
    Z=nodal(U);DZ=None if D is None else nodal(D[0])
    array_csv(out/'nodes.csv',['load','node','ux_mm','uy_mm','uz_mm']+([] if D is None else ['dux_mm','duy_mm','duz_mm']),
      ([key,i,*Z[j,r],*([] if D is None else DZ[j,r])] for j,key in enumerate(keys) for r,i in enumerate(nid)))
    array_csv(out/'members.csv',['load','member','N_kN','critical_by_prediction']+([] if D is None else ['dN_kN']),
      ([key,i,N[j,r]*.001,int(r in marked),*([] if D is None else [D[1][j,r]*.001])] for j,key in enumerate(keys)
       for marked in [set(audit['critical'][j])] for r,i in enumerate(mid)))
    array_csv(out/'reactions.csv',['load','node','axis','R_kN']+([] if D is None else ['dR_kN']),
      ([key,nid[i//3],'XYZ'[i%3],R[j,r]*.001,*([] if D is None else [D[2][j,r]*.001])] for j,key in enumerate(keys) for r,i in enumerate(c)))
    records=[];review0=set();misses=0;peakregret=0.;presentcount=0
    for sig,key in [(1,'T'),(-1,'C')]:
        mag=sig*N;w=mag.argmax(0);env=audit['env'][key]
        bc=None if result['total_bound'] is None else result['total_bound'][1]
        if T is not None:actual=sig*T[1];q0=actual.argmax(0)
        for j,idx in enumerate(w):
            val=mag[idx,j];tail=[];why=[]
            b=bc if result['member_cap'] is None else result['member_cap'][:,j]
            if audit['priority'][j]:why.append('PRIORITY')
            if env['ties'][j]>1 and val>0:why.append('CONTROL_TIE')
            if b is not None:
                upper=mag[:,j]+b
                other=max(np.max(upper[:idx],initial=-np.inf),np.max(upper[idx+1:],initial=-np.inf))
                if val>0 and val-b[idx]<=max(0.,other):why.append('CONTROL_UNRESOLVED')
                if val<=0 and max(upper)>=0:why.append('SIGN_UNRESOLVED')
            elif audit['approximate']:why.append('NO_CONTROL_BOUND')
            if T is not None:
                best=q0[j];a=actual[best,j];chosen=actual[idx,j]
                hit=val>0 and chosen>=a-max(1.e-6,abs(a)*1.e-8)
                if a>0:
                    presentcount+=1
                    if not hit:
                        why.append('MISS');misses+=1
                    peakregret=max(peakregret,a-chosen)
                if a<=0 and val>0:why.append('FALSE_SIGN')
                tail=[keys[best] if a>0 else '',max(a,0.),chosen,a-chosen if a>0 else '',val-chosen,int(hit) if a>0 else '']
            if why:review0.add(int(mid[j]))
            if b is None:
                extra=['','','','']
            else:
                lower=mag[:,j]-b
                possible=(upper>=lower.max())&(upper>0)
                extra=[b[idx],int(possible.sum()),' '.join(k for k,p in zip(keys,possible) if p),
                    'strict' if val-b[idx]>max(0.,other) else 'absent' if upper.max()<0 else 'open']
            records.append([mid[j],key,keys[idx] if val>0 else '',max(0.,val)*.001,keys[idx],val,env['ties'][j] if val>0 else 0,'|'.join(why),*extra,*tail])
    array_csv(out/'envelopes.csv',['member','sign','control','envelope_kN','signed_pick','signed_extreme_N','ties','review','cap_at_pick_N','possible_count','possible_keys','interval_decision']+
        ([] if T is None else ['FE_control','FE_envelope_N','actual_at_pick_N','regret_N','bias_N','hit']),records)
    meta0.update(input_sha=sha(src),input_name=src.name,loads=len(keys),nodes=len(nid),bars=len(mid),review_members=len(review0),
                 original_training_scope_flags=audit['flags'],derivative_ids=[] if jac is None else list(map(int,mid[result['order']])))
    if T is not None:
        meta0.update(total_hits=int(sum(A['err_joint'])),mean_E=float(np.mean(A['err_E'])),control_judgements=presentcount,
                   missed_control=misses,max_regret_N=peakregret)
    dump(out/'summary.json',meta0)
    desc={'fe':'稀疏有限元','band':'低频基及有界拟合','guard':'经误差界检查的低频基及有界拟合','probe':'平滑试探位移及初次拟合'}
    lines=['# 静力正演算例','',f"本次采用{desc[meta0['used']]}。共 {len(nid)} 个节点、{len(mid)} 根杆、{len(keys)} 个荷载工况。",
      '本算例只计算小变形线弹性铰接轴杆的静力响应。请先核对输入单位、约束和完整节点力。重要杆件仍应复核。','']
    if 'fallback' in meta0:lines+=['误差界检查未能确认全部指定精度，已切换到有限元。原因及受影响的工况见 summary.json。','']
    if T is not None:lines+=[f"全量重装对照下，{meta0['total_hits']}/{len(keys)} 个工况达到总响应联合判据。分向控制组合共 {misses} 个未命中。",'']
    if D is not None:lines+=['增量为折减后减折减前。单独计算增量平衡，不用两个总解相减。检查 cases.csv 中的微弱增量及相对误差标记。','']
    lines+=['|荷载|竖向峰点|竖向峰值绝对值 / mm|最大压力 / kN|最大拉力 / kN|','|---|---:|---:|---:|---:|']
    for j,k in enumerate(keys):
        lines.append(f"|{k}|{A['peak_node_id'][j]}|{A['peak_abs_mm'][j]:.6g}|{A['max_C_kN'][j]:.6g}|{A['max_T_kN'][j]:.6g}|")
    lines+=['','节点坐标系下拉力为正。envelopes.csv 的 T 为拉向，C 为压向，幅值均取非负数。无该向受力时控制组合留空。']
    (out/'说明.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return meta0
def change_tuple(k):
    try:
        a,b=k.split(':');return int(a),float(b)
    except (TypeError,ValueError) as e:raise argparse.ArgumentTypeError('Use MEMBER:DROP, e.g. 1743:0.0001') from e
if __name__=='__main__':
    cli=argparse.ArgumentParser(description='Forward analysis of pin-jointed axial structures, SI units')
    cli.add_argument('model',type=Path);cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--change',type=change_tuple,action='append',default=[])
    cli.add_argument('--mode',choices=['M','G'],default='M')
    cli.add_argument('--method',choices=['fe','band','probe','guard'],default='fe')
    cli.add_argument('--steps',type=int,choices=[1,2,4],default=2)
    for k in ['verify','refine','jacobian']:cli.add_argument('--'+k,action='store_true')
    a=cli.parse_args()
    require(__debug__,'Use ordinary Python without -O')
    case0=parse(a.model)
    R=run(case0,a.change,a.mode,a.method,a.steps,a.verify,a.refine,a.jacobian)
    y=write(a.out,a.model,R)
    print(y['used'],y['loads'],'loads',y['review_members'],'members flagged')

