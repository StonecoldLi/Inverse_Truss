"""Command-line front end for the portable multi-load truss solver. See README.md."""
from response import *
import argparse
def rowval(v):
    if isinstance(v,(float,np.floating)):
        if not np.isfinite(v):return ''
        return f'{v:.14g}'
    return v
def array_csv(path,fields,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file);w.writerow(fields);w.writerows([rowval(v) for v in row] for row in rows)
def export(out,case,result,method,seed,src):
    out=Path(out)
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),'Output directory must be absent or empty. Choose a new --out path.')
    out.mkdir(parents=True,exist_ok=True)
    Y,delta,audit,details,ref=result
    x=case.x;names=case.names;ids=case.ids;nid=ids['node_ids'];mid=ids['member_ids'];c=x['fixed'];f=x['free']
    H=audit['cases'];m=len(mid);z=np.arange(m)
    cols=list(H)
    # Positive pressure reported as a magnitude in the envelope. N remains tension positive.
    warnings=[]
    for j,key in enumerate(names):
        issues=[]
        if audit['approximate']:issues=['FE_REVIEW',*audit['flags']]
        elif case.state:issues=['KNOWN_CHANGE']
        if H['active_nodes'][j]<=4:issues.append('LOCAL_OR_ZERO')
        if H['free_force_N'][j]<=1e-6:issues.append('NO_FREE_LOAD')
        if H['peak_ties'][j]>1:issues.append('PEAK_TIE')
        if H['work_J'][j]<=0 and H['free_force_N'][j]>1.e-6:issues.append('WORK')
        if max(H[q][j] for q in ('residual_direct','residual_recovered','constitutive','reaction'))>1.e-6:issues.append('RESIDUAL')
        if ref is not None and not H['error_joint'][j]:issues.append('JOINT_MISS_OR_UNDEFINED')
        warnings.append('|'.join(issues))
    array_csv(out/'cases.csv',['case',*cols,'flags'],([k,*[H[q][i] for q in cols],warnings[i]] for i,k in enumerate(names)))
    U=np.zeros((len(names),x['xyz_m'].size));U[:,f]=Y[0];U=U.reshape(len(names),-1,3)
    R=Y[2];N=Y[1]
    if delta is not None:
        DU=np.zeros(U.shape);DU.reshape(len(names),-1)[:,f]=delta[0]
    def node_rows():
        for i,key in enumerate(names):
            for j,n in enumerate(nid):
                yield [key,n,*(U[i,j]*1000),*(() if delta is None else DU[i,j]*1000)]
    def member_rows():
        for i,key in enumerate(names):
            important=np.zeros(m,int);important[audit['critical'][i]]=1
            for j,k in enumerate(mid):
                yield [key,k,N[i,j]/1e3,important[j],*(() if delta is None else [delta[1][i,j]/1e3])]
    def reaction_rows():
        for i,key in enumerate(names):
            for j,k in enumerate(c):
                yield [key,nid[k//3],'XYZ'[k%3],R[i,j]/1e3,*(() if delta is None else [delta[2][i,j]/1e3])]
    array_csv(out/'nodes.csv',['case','node','ux_mm','uy_mm','uz_mm']+([] if delta is None else ['dux_mm','duy_mm','duz_mm']),node_rows())
    array_csv(out/'members.csv',['case','member','N_kN','critical_compression']+([] if delta is None else ['dN_kN']),member_rows())
    array_csv(out/'reactions.csv',['case','node','axis','reaction_kN']+([] if delta is None else ['dR_kN']),reaction_rows())
    fields=['member','sense','envelope_kN','control','ties','priority','signed_argmax','signed_value_kN','flags']
    if ref is not None:fields+=['FE_envelope_kN','FE_argmax','FE_at_pick_kN','loss_kN','positive_loss_kN','bias_at_pick_kN','envelope_gap_kN','hit']
    records=[];maxloss={}
    for s,key in [(1,'T'),(-1,'C')]:
        v=audit['env'][key];p=v['index']
        if ref is not None:
            true=ref[1]*s/1e3
            om=true.max(0);at=true[p,z];best=true.argmax(0)
            L=om-at
            maxloss[key]=float(np.max(L[om>0])) if (om>0).any() else None
        for j,k in enumerate(mid):
            ok=v['positive'][j];chosen=names[p[j]];mag=v['signed_peak_kN'][j]
            flags=[] if ok else ['NO_SIGN']
            if ok and v['ties'][j]>1:flags.append('TIE')
            if audit['approximate'] and audit['priority'][j]:flags.append('FE_PRIORITY')
            tail=[]
            if ref is not None:
                hit=ok and (at[j]>=om[j]-max(1e-9,1e-8*abs(om[j])))
                if om[j]>0 and not hit:flags.append('FE_MISS')
                if om[j]<=0 and ok:flags.append('FALSE_SIGN')
                if om[j]>0:tail=[om[j],names[best[j]],at[j],L[j],om[j]-max(0.,at[j]),mag-at[j],mag-om[j],int(hit)]
                else:tail=[0,'','','','','','','']
            records.append([k,key,v['value_kN'][j],chosen if ok else '',v['ties'][j] if ok else 0,int(audit['priority'][j]),chosen,mag,'|'.join(flags),*tail])
    array_csv(out/'envelopes.csv',fields,records)
    pack=dict(node_ids=nid,member_ids=mid,free=f,fixed=c,cases=np.array(names),actual_F_N=case.C@x['F'],u_free_m=Y[0],N_tension_N=N,R_fixed_N=R)
    if delta is not None:pack.update(delta_u_m=delta[0],delta_N_N=delta[1],delta_R_N=delta[2])
    if ref is not None:pack.update(FE_u_m=ref[0],FE_N_N=ref[1],FE_R_N=ref[2])
    np.savez(out/'fields.npz',**pack)
    summary=dict(source=src.name,input_sha256=sha(src),method=method,seed=seed if method in ('gnn','learned') else None,
        units='CSV mm and kN unless column indicates otherwise; NPZ m,N',state=case.state,rank_one=details,nodes=len(nid),members=len(mid),
        basis=len(case.basic),cases=len(names),priority_count=int(audit['priority'].sum()),checked_FE=ref is not None,domain_flags=audit['flags'],
        max_signed_loss_kN=maxloss,joint_hits=int(H['error_joint'].sum()) if ref is not None else None,
        mean_E=float(H['error_E'].mean()) if ref is not None else None,alerted=[k for k,v in zip(names,warnings) if v])
    dump(out/'summary.json',summary)
    lines=['# 多工况正演结果','',f"输入 {src.name}，{len(nid)} 个节点，{m} 根杆，{len(case.basic)} 个基本载，{len(names)} 个组合。方法 {method}。"]
    if audit['approximate']:
        lines+=['','**代理结果仅用于探索。全部组合请用稀疏有限元复核。** 优先标记的杆包括各载预测压力前 10%、正负包络各前 5% 及已指定的变刚度杆。未标记的杆也可能漏判。']
        if audit['flags']:lines+=['','需关注的输入特征包括 '+ '、'.join(audit['flags'])+'。含义见 README.md。']
    else:
        lines+=['','已使用稀疏有限元。结果适用于当前线弹性铰接模型。正式使用前请核对支承、实际节点力和自重，并另行验算稳定与承载力。']
    if case.state:
        lines+=['',f"杆 {case.state['member']} 的截面折减 {case.state['drop']:.2%}，模式 {case.state['mode']}，基本载中扣除自重 {case.state['weight_removed_N']:.6f} N。所有增量均为改变后减改变前。"]
    if ref is not None:
        lines+=['',f"另用全量重装有限元校核。三通道联合命中 {summary['joint_hits']}/{len(names)}，综合误差均值 {summary['mean_E']:.5%}。近零分母和无定义的决定系数不计通过。"]
    lines+=['','## 控制组合','', '|方向|杆号|组合|幅值 kN|','|---|---:|---|---:|']
    for s,q in [('T','拉'),('C','压')]:
        e=audit['env'][s];j=e['value_kN'].argmax()
        if e['positive'][j]:lines.append(f"|{q}|{mid[j]}|{names[e['index'][j]]}|{e['value_kN'][j]:.5f}|")
        else:lines.append(f"|{q}|无|无|0|")
    lines+=['','## 逐载检查','', '|组合|竖向峰值绝对值 mm|节点|直接轴力平衡残差比|标记|','|---|---:|---:|---:|---|']
    for j,k in enumerate(names):
        flags=warnings[j].replace('|','、') or '无'
        lines.append(f"|{k}|{H['peak_abs_mm'][j]:.5f}|{H['peak_node_id'][j]}|{H['residual_direct'][j]:.3g}|{flags}|")
    lines+=['','节点位移见 nodes.csv，轴力见 members.csv，约束方向反力见 reactions.csv。envelopes.csv 按杆区分拉 T 和压 C，无该符号时包络为零，控制组合留空。signed_argmax 单列保留代数寻优结果。']
    (out/'review.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return summary
def job(path,out,method='fe',seed=11,member=None,drop=None,mode='M',check=False):
    base=parse(path);specific=member is not None or drop is not None or mode=='G'
    case=change(base,member,drop,mode) if specific else base
    net=weights(method,seed)
    result=run_case(case,method,net,base,check)
    return export(out,case,result,method,seed,Path(path))
def main():
    p=argparse.ArgumentParser(description='多荷载铰接桁架静力正演。基础输入和 NPZ 采用 m、N，表格采用 mm、kN。')
    p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True,help='新目录或空目录')
    p.add_argument('--method',choices=['fe','gnn','v4','v64','learned'],default='fe')
    p.add_argument('--seed',type=int,choices=SEEDS,default=11)
    p.add_argument('--member',type=int,help='原杆号');p.add_argument('--drop',type=float,help='刚度折减比例，例如 0.10')
    p.add_argument('--mode',choices=['M','G'],default='M',help='M 外力固定。G 同步扣除裸杆自重。')
    p.add_argument('--check',action='store_true',help='另按每个实际荷载重新装配有限元并输出对照')
    arg=p.parse_args()
    try:r=job(arg.input,arg.out,arg.method,arg.seed,arg.member,arg.drop,arg.mode,arg.check)
    except (ValueError,TypeError,KeyError,OSError,np.linalg.LinAlgError,RuntimeError) as err:p.error(str(err))
    print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
