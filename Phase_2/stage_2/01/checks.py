"""Fixed-weight sign projection and final verification, including the observed permutation failure."""
from evaluate import *
from renumber import run as renumber
from collections import Counter

@torch.no_grad()
def odd_check():
    """Does removing the parity error alone improve the selected, nonlinear operator?"""
    deterministic(CFG['seed'])
    lock=read("selection.json")
    arm=lock["healthy"]
    ep=lock["locked"][arm]
    net,_=restore(arm,ep,"cpu")
    rows=[]
    for role in ("T","V"):
        data=load(role)
        z=tensors(data,'cpu')
        a,_=forward(net,z,'health','direct')
        neg={t:v|dict(F=-v['F']) for t,v in z.items()}
        b,_=forward(net,neg,'health','direct')
        for method,out in [('direct',a),('odd',{k:(a[k]-b[k])*.5 for k in a})]:
            detail=list(healthy_rows(dict(arm=arm,epoch=ep,snapshot='best',role=role),data,out,method))
            rows.append(aggregate(detail))
            for family in ('F1','C1','C2'):
                rows.append(aggregate([r for r in detail if r['family']==family],family))
    table('odd_projection.csv',rows)

def verify():
    lock=read("selection.json")
    need(sha(ROOT/'selection.json')==read("evaluation.json")["selection_sha"],"selection")
    result={}
    for arm in lock['arms']:
        cfg=read(RUNS/arm/'result.json')
        curve=csvrows(RUNS/arm/'curve.csv')
        n=24 if cfg['mode']=='health' else 12
        need(len(curve)==cfg['epochs'] and all(int(r['step'])==i*n and int(r['epoch'])==i
            and np.isfinite(float(r['V'])) for i,r in enumerate(curve,1)),'curve:'+arm)
        ep=int(min(curve,key=lambda r:float(r['V']))['epoch'])
        need(ep==cfg['best']==lock['locked'][arm] and int(curve[-1]['step'])==1200,'best')
        result[arm]=cfg
    for group,field in [('health_grid','local'),('damage_grid','paired')]:
        need(lock[field]==min(CFG[group],key=lambda k:result[k]['val']),'grid_choice')
    need(lock['healthy']==min([lock['local'],'range'],key=lambda k:result[k]['val']),'healthy_choice')
    need(len(set(c['init_sha'] for c in result.values()))==1,'init')
    snapshots=csvrows('snapshot_index.csv')
    expected={(a,str(ep),role) for a,c in result.items() for ep in (2,c['best'],c['epochs']) for role in 'TVBR'}
    need(len(expected)==len(snapshots) and expected=={(r['arm'],r['epoch'],r['role']) for r in snapshots},'roster')
    # The two diagnostic probes are not part of the training or model ranking.
    tests=renumber('range')+renumber(lock['paired'])
    table('renumber_trained.csv',tests)
    need(all(r['passed'] for r in tests),'relabel')
    odd_check()
    failed=[]
    for r in csvrows('renumber.csv'):
        need(r['passed']=='True','init_renumber')
    old=ROOT/'superseded_center'
    if old.exists():
        for r in csvrows(old/'renumber_before.csv'):
            if r['passed']=='False':
                failed.append(dict(type='superseded_cell_assignment',model=r['model'],tag=r['tag'],
                                  value=r['cell_change'],metric='changed_cells',source='superseded_center/renumber_before.csv'))
    for r in csvrows('model_controls.csv'):
        if r['arm']==lock['healthy'] and r['case']=='support':
            failed.append(dict(type='support_only',model=r['arm'],tag=r['tag'],channel=r['channel'],
                               value=r['absolute'],metric='absolute_SI',source='model_controls.csv'))
    cases=csvrows('healthy_cases.csv')
    for role in 'TVBR':
        for method in ('direct','basis','recovered'):
            data=[r for r in cases if r['role']==role and r['arm']==lock['healthy'] and
                  r['method']==method and 'best' in r['snapshot']]
            need(len(data)==dict(T=12,V=6,B=6,R=12)[role]*24,'cases')
            for r in sorted(data,key=lambda r:-float(r['total']))[:5]:
                failed.append(dict(type='tail_'+method,model=r['arm'],tag=r['tag'],role=role,
                                case=r['case'],metric='mean_rel_L2',value=r['total'],source='healthy_cases.csv'))
    for r in csvrows('paired_cases.csv'):
        if r['arm']!=lock['paired'] or 'best' not in r['snapshot']: continue
        for q in Q:
            if r[q+'_strong']=='True' and r[q+'_win']=='False':
                failed.append(dict(type='lost_to_zero_increment',model=r['arm'],tag=r['tag'],
                    channel=q,role=r['role'],value=r[q+'_rel'],metric='delta_rel',source='paired_cases.csv'))
    for r in csvrows('direction_checks.csv'):
        if r['fd_pass']!='True' or (r['arm']==lock['paired'] and int(r['epoch'])==lock['locked'][lock['paired']]
               and r['negative']=='True'):
            failed.append(dict(type='fd_error' if r['fd_pass']!='True' else 'opposite_direction',
                        model=r['arm'],tag=r['tag'],member=r['member'],channel=r['channel'],point=r['point'],
                        value=r['cosine'],metric='cosine',source='direction_checks.csv'))
    for r in csvrows('direction_summary.csv'):
        if r['arm']==lock['paired'] and r['strong_valid']=='0' and int(r['epoch'])==lock['locked'][lock['paired']]:
            failed.append(dict(type='not_evaluable',model=r['arm'],mode=r['mode'],channel=r['channel'],
                          point=r['point'],value='0/'+r['total'],metric='strong_valid',source='direction_summary.csv'))
    table('failures.csv',failed)
    runtime=dict(accepted_updates=sum(c['step'] for c in result.values()),
        accepted_wall_s=sum(c['wall_s'] for c in result.values()),
        fit_s=sum(c['train_s'] for c in result.values()),
        V_s=sum(c['validation_s'] for c in result.values()),snapshots=len(expected)//4,
        examples=Counter(r['type'] for r in failed))
    if old.exists():
        superseded=[r for r in csvrows(old/'training.csv') if r['arm'] not in CFG['health_grid']]
        runtime.update(superseded_updates=sum(int(r['step']) for r in superseded),
                       superseded_wall_s=sum(float(r['wall_s']) for r in superseded))
    save('verification.json',runtime)
    print(runtime)

if __name__=='__main__':verify()
