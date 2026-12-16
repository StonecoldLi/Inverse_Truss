"""Read sealed stencil solutions; compare FP64 model JVP, finite differences and FE."""
from predict import *
from Phase_2.src.p2_mechanics import sensitivity as sens
from gradients import cos
from collections import defaultdict
import io,time

def gather():
    arc=Pilot('V').arc
    dirs=arc.obj(D/'expected_locked.json')['gradients']
    refs=arc.table(REV/'tables/gradient_sources.csv')
    source={(int(r['direction']),float(r['d'])):r for r in refs}
    need(len(dirs)==19 and len(source)==len(refs)==171,'directions')
    data=load('V')|load('T',seats=['s00_H'])
    for num,(seat,member,mode) in enumerate(dirs):
        t=f's{seat:02d}_H'
        g=data[t]
        need((g['role'],mode) in [('T','G'),('V','M')],'direction_scope')
        j=g['members'][g['ids'].index(member)]
        x=g['xyz_m']
        i,k=g['connectivity'].T
        diff=x[k]-x[i]
        L=np.linalg.norm(diff,axis=1)
        unit=diff/L[:,None]
        fixed=g['supports'].ravel()
        fp=np.zeros_like(x)
        if mode=='G':
            fp[[i[j],k[j]],2]=.5*9.81*g['density_kg_m3'][j]*g['area_m2'][j]*L[j]
        y={q:{} for q in Q}
        for d in sens.VALUES:
            r=source[num,d]
            tag=t if d==0 else f's{seat:02d}_{mode}_{member}_{round(10000*d):04d}'
            path=D/'states'/tag/'responses.npz'
            need(r['passed']=='True' and r['tag']==tag and arc.pin(path)==r['source_sha256'],'stencil')
            with np.load(io.BytesIO(arc.get(path)),allow_pickle=False) as z:
                need(rel(z['C06_F'].reshape(-1,3),g['F'][32]+d*fp)<1e-12,'F(d)')
                y['u'][d]=z['C06_u'][~fixed]
                y['N'][d]=z['C06_N']
                y['R'][d]=z['C06_R'][fixed]
        fe={}
        for d in sens.POINTS:
            path=D/'gradients'/f'direction{num:02d}'/f'point_{round(d*100)}.npz'
            with np.load(io.BytesIO(arc.get(path)),allow_pickle=False) as z:
                fe[d]={q:z[q] for q in ('u','N')}
                need(np.array_equal(z['free'],np.flatnonzero(~fixed)) and rel(z['f_prime'],fp.ravel())<1e-12,
                     'tangent_mask')
            nodal=-fp.copy()
            dn=fe[d]['N'][:,None]*unit
            np.add.at(nodal,i,-dn)
            np.add.at(nodal,k,dn)
            fe[d]['R']=nodal.ravel()[fixed]
        yield dict(direction=num,tag=t,member=member,mechanism=mode,bars=g['bars'],
                   family=g['family'],member_role=['upper','lower','web'][g['ids'].index(member)]),g,j,fp,y,fe

def net_series(net,g,j,fp):
    static=features(g,'cpu',torch.float64)
    force=torch.from_numpy(g['F'][32])
    delta=torch.from_numpy(fp)
    vec=torch.zeros(g['bars'],dtype=torch.float64)
    vec[j]=1.
    def fun(d):
        return net(single(static,force+delta*d,vec*d))
    values={q:{} for q in Q}
    ad={}
    with torch.no_grad():
        for d in sens.VALUES:
            for q,v in zip(Q,fun(vec.new_tensor(d))):
                values[q][d]=v.numpy()
        for d in sens.POINTS:
            _,tangent=torch.func.jvp(fun,(vec.new_tensor(d),),(vec.new_tensor(1.),))
            ad[d]={q:v.numpy() for q,v in zip(Q,tangent)}
    return values,ad

def gramrow(key,cols):
    name,epoch,tag,d,q=key
    a=np.column_stack([v for member,v in cols])
    norm=np.linalg.norm(a,axis=0)
    valid=norm>0
    normal=a[:,valid]/norm[valid]
    gram=normal.T@normal
    sv=np.linalg.svd(a,compute_uv=False)
    sn=np.linalg.svd(normal,compute_uv=False)
    off=gram[np.triu_indices(len(gram),1)]
    return dict(arm=name,epoch=epoch,tag=tag,point=d,channel=q,
            members=' '.join(m for m,v in cols),column_norm=json.dumps(norm.tolist()),
            cosine_Gram=json.dumps(gram.tolist()),sv=json.dumps(sv.tolist()),unit_sv=json.dumps(sn.tolist()),
            min_max_ratio=sv[-1]/sv[0] if sv[0] else None,
            rank=int(np.linalg.matrix_rank(a)),valid=int(valid.sum()),
            mean_pair_cos=float(off.mean()) if off.size else None,
            max_pair_cos=float(off.max()) if off.size else None)

def main():
    deterministic(CFG["seed"])
    start=time.perf_counter()
    refs=list(gather())
    rows=[]
    gram=defaultdict(list)
    vectors={}
    for arm in ['FE']+CFG['damage_grid']:
        cfg=read(RUNS/arm/'result.json') if arm!='FE' else {}
        epochs=sorted(set([cfg['best'],cfg['epochs']])) if cfg else [0]
        for epoch in epochs:
            if cfg:
                net,_=restore(arm,epoch,'cpu')
                net=net.double().requires_grad_(False)
            for info,g,j,fp,y,fe in refs:
                series,ad=net_series(net,g,j,fp) if cfg else (y,fe)
                for d in sens.POINTS:
                    for c,q in enumerate(Q):
                        tau=max(CFG['signal'][c],.001*np.linalg.norm(y[q][0.]))
                        signal=np.linalg.norm(y[q][.1]-y[q][0.])
                        ref,v=fe[d][q],ad[d][q]
                        check,_=sens._compare(series[q],d,v,tau)
                        test=check[-1]
                        rn,pn=np.linalg.norm(ref),np.linalg.norm(v)
                        good=rn>1.e-12*tau/.1 and pn>1.e-12*tau/.1
                        cosine=cos(v,ref) if good else None
                        rows.append(dict(**info,arm=arm,epoch=epoch,point=d,channel=q,tau=tau,delta_010=signal,
                            strong=bool(signal>tau),direction_valid=bool(good),fe_norm=rn,norm=pn,
                            rel_FE=rel(v,ref,tau/.1),ratio=pn/rn if good else None,cosine=cosine,
                            negative=bool(cosine<0) if good else None,coarse=test['e_coarse'],fine=test['e_fine'],
                            fd_pass=test['passed']))
                        if info['mechanism']=='M':
                            gram[arm,epoch,info['tag'],d,q].append((info['member'],v))
                        if cfg:
                            vectors[f"{arm}_{epoch}_{info['direction']}_{int(d*100)}_{q}"]=v
            print(arm,epoch,len(rows),'elapsed',round(time.perf_counter()-start,2),flush=True)
    table('direction_checks.csv',rows)
    table('direction_gram.csv',[gramrow(k,v) for k,v in gram.items()])
    np.savez(ROOT/'jvp.npz',**vectors)
    summary=[]
    for arm in ['FE']+CFG['damage_grid']:
        for ep in sorted({r['epoch'] for r in rows if r['arm']==arm}):
            for mech in 'MG':
                for d in sens.POINTS:
                    for q in Q:
                        a=[r for r in rows if (r['arm'],r['epoch'],r['mechanism'],r['point'],r['channel'])==(arm,ep,mech,d,q)]
                        valid=[r for r in a if r['direction_valid'] and r['fd_pass']]
                        strong=[r for r in valid if r['strong']]
                        mean=lambda b,f:np.mean([r[f] for r in b]) if b else 'not_evaluable'
                        summary.append(dict(arm=arm,epoch=ep,mode=mech,point=d,channel=q,total=len(a),
                            fd_pass=sum(r['fd_pass'] for r in a),max_fine=max(r['fine'] for r in a),
                            valid=len(valid),strong=sum(r['strong'] for r in a),strong_valid=len(strong),
                            negative=sum(r['negative'] for r in valid),cosine=mean(valid,'cosine'),
                            ratio=mean(valid,'ratio'),strong_cosine=mean(strong,'cosine'),strong_ratio=mean(strong,'ratio')))
    table('direction_summary.csv',summary)
    print('Failures',sum(not r['fd_pass'] for r in rows))
    need(all(r['fd_pass'] for r in rows),'direction_fd')

if __name__=='__main__': main()
