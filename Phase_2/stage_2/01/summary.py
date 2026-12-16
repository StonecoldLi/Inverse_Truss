"""Compact per-role summaries, keeping the longer tables as the primary evidence."""
from common import *
from collections import defaultdict

def mean(rows,key):
    return np.mean([float(r[key]) for r in rows]) if rows else 'not_evaluable'

def summarize():
    sel=read('selection.json')
    curves=csvrows('training.csv')
    allrows=csvrows('healthy_factorial.csv')
    paired=csvrows('paired_cases.csv')
    score=csvrows('bypass_2x2.csv')
    compact=[]
    increments=[]
    for arm in sel['arms']:
        ep=sel['locked'][arm]
        for role in 'TVBR':
            def use(r):
                return r['arm']==arm and int(r['epoch'])==ep and r['role']==role
            if arm not in CFG['damage_grid']:
                a=[r for r in allrows if use(r) and r['method']=='direct']
                total,=[r for r in a if r['subset']=='all']
                subsets={r['subset']:r['total'] for r in a if r['subset'] in ['F1','C1','C2']}
                basis,=[r for r in allrows if use(r) and r['method']=='basis' and r['subset']=='all']
                compact.append(dict(arm=arm,epoch=ep,role=role,channels='uNR',total=total['total'],
                    u=total['u'],N=total['N'],R=total['R'],basis_total=basis['total'],**subsets))
                continue
            a=[r for r in paired if use(r)]
            b,=[r for r in score if use(r)]
            item=dict(arm=arm,epoch=ep,role=role,channels='uN',total=b['total_rel_L2'])
            for q in Q:
                item[q]=(mean(a,'h_'+q)+mean(a,'m_'+q))/2
                per_parent=defaultdict(list)
                strong=[r for r in a if r[q+'_strong']=='True']
                weak=[r for r in a if r[q+'_strong']=='False']
                for r in strong:
                    per_parent[r['tag'].split('_')[0]].append(float(r[q+'_rel']))
                macro=np.mean([np.mean(v) for v in per_parent.values()]) if per_parent else 'not_evaluable'
                wins=sum(r[q+'_win']=='True' for r in strong)
                if q!='R':
                    old=b[q+'_delta_rel_strong_macro']
                    need((old==macro if not per_parent else abs(float(old)-macro)<1e-12) and
                         wins==int(b[q+'_wins']) and len(strong)==int(b[q+'_strong']),'delta_score')
                increments.append(dict(arm=arm,role=role,epoch=ep,channel=q,valid=len(a),planned=b['planned'],
                    strong_valid=len(strong),wins=wins,win_rate=wins/len(strong) if strong else 'not_evaluable',
                    strong_parents=len(per_parent),delta_macro=macro,weak_abs_micro_SI=mean(weak,q+'_err')))
            need(abs(float(item['total'])-.5*(item['u']+item['N']))<1e-12,'W378')
            for family in ['F1','C1','C2']:
                group=[r for r in a if r['family']==family]
                item[family]=sum(mean(group,s+'_'+q) for s in 'hm' for q in ('u','N'))/4
            compact.append(item)
    table('best_scores.csv',compact)
    table('increment_summary.csv',increments)
    summary=[]
    for r in csvrows('direction_summary.csv'):
        if r['mode']!='M' or r['arm']!='FE' and int(r['epoch'])!=sel['locked'][r['arm']]:continue
        matches=[v for v in csvrows('direction_gram.csv') if all(v[k]==r[k] for k in ('arm','epoch','point','channel'))]
        need(len(matches)==6,'gram')
        summary.append(dict(**r,mean_inter_bar_cos=mean(matches,'mean_pair_cos'),
                   mean_sv_min_max=mean(matches,'min_max_ratio'),min_rank=min(int(v['rank']) for v in matches)))
    table('best_directions.csv',summary)
    print('Selected',sel['healthy'],sel['paired'])
    for r in compact:
        if r['role']=='V': print(r['arm'],r['epoch'],r['total'])
    print('Summary tables verified.')

if __name__=='__main__':summarize()
