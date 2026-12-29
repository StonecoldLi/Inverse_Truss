"""Summaries for the single-node geometric test and alternative sensor coverage."""
from bridge import *
def run(out):
    path=RES/'locality'
    inv=read(path/'structures.csv');checks=read(path/'checks.csv')
    keys={r['g'] for r in checks}
    assert len(inv)==40 and len(checks)==10 and sum(int(r['bars']) for r in inv)==54790
    q={k:int(sum(col(inv,k))) for k in ['local','unique_nodes','missing_members','missing_strict','both','geometric_only','component_only']}
    for k in ['be_err','h_err','force_err_N','derivative_err_m','u_err_m','N_err_N','R_err_N','remote_ratio','max_j','L_check','match_pair','match_best']:q['max_'+k]=float(max(col(checks,k)))
    verify=read(RES/'local_mapdl/delta.csv')
    for k in ['local_err_m','remote_m','native_N','recovered_N','R_N']:q['link_'+k]=float(max(col(verify,k)))
    assert len(verify)==12
    table(out/'endpoint.csv',[q])
    z=read(path/'responses.csv');meas=read(path/'compare.csv')
    trial=group(meas,'d','scenario','layout')
    rs=[];keys_layout=['old','priority','greedy','add']
    eps=1.e-10
    loc={(r['g'],r['bar']) for r in read(path/'changes.csv') if not int(r['in_set'])}
    cap=[]
    for k in sorted(keys):
        a=read(RES/'station/models'/(k+'_pred.csv'))
        cap.extend(r for r in a if (r['g'],r['member']) in loc)
    pct=[]
    for (s,),rows in group(cap,'step').items():
        assert len(rows)==len(loc)
        pct.append(dict(s=s,count=len(loc),safeZ=int(sum(col(rows,'Zmax')>col(rows,'bZ'))),
                    p_confirmed=int(sum(col(rows,'over99'))),max_delta_um=max(col(rows,'error10_um')),
                    largest_cap_um=max(col(rows,'bound10_um'))))
    table(out/'endpoint_bound.csv',pct)
    rho=col(z,'rho')
    assert len(z)==17728
    for d in LEVELS:
        scale=d/(1.-d*rho)
        for kind in ['pair','best']:
            a=col(z,kind+'_raw')*scale
            if d==.1:
                tiny={(r['g'],r['bar']) for r,signal in zip(z,a) if signal<eps}
                assert tiny==loc
            for w in keys_layout:
                data=trial[str(d),kind,w]
                k1=col(z,w+'_'+kind)*scale
                c=dict(d=d,scenario=kind,layout=w,n=len(data),time_points=len(k1))
                for t in 'stations old_stations bars old_weak weak old_tiny tiny improved new_weak improved_local weak_local'.split():
                    c[t]=int(sum(col(data,t)))
                c.update(min_um=float(min(k1)),p10_um=np.quantile(k1,.1),p50_um=np.median(k1),
                         old_p50_um=np.median(a),gain=int(sum(col(data,'old_weak')>col(data,'weak'))),
                         loss=int(sum(col(data,'old_weak')<col(data,'weak'))),
                         same=int(sum(col(data,'old_weak')==col(data,'weak'))))
                assert c['bars']==len(k1) and c['weak']==c['old_weak']-c['improved']+c['new_weak']
                assert c['weak']==sum(k1<NOISE*1.e6)
                rs.append(c)
    table(out/'placement.csv',rs)
    print('Endpoint',q['local'],q['missing_members'],q['both'],q['geometric_only'])
    for v in pct:print(v)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

