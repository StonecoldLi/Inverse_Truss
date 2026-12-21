"""Build the handoff table. Diagnostic exceedances are always retained separately."""
from run import *
from itertools import product
from collections import Counter
import numpy as np
def main():
    results=[];bad=[]
    def put(k,p,n,src,scope='primary'):
        need(0<=p<=n and n>0,k)
        results.append(dict(check=k,scope=scope,passed=int(p),denominator=int(n),failed=int(n-p),evidence=src))
        if scope=='primary':need(p==n,k)
    def allrows(k,f,n,col='passed'):
        a=read(f);need(len(a)==n,k)
        put(k,sum(int(r[col]) for r in a),n,f)
    allrows('mirror.Z_XZ','mirror.csv',4)
    c=obj('config.json')
    need(stamp(K1)==c['K1'] and stamp(SRC)==c['source_sha'],'current')
    need(stamp('verification/checklist_v1.4_before.txt')==c['checklist_before'],'original')
    need(all(stamp(p)==v for group in (c,obj('verification/generated.json'),obj('submission.json')) for p,v in group['files'].items()),'drift')
    put('registered_Z',len(set(r['node'] for r in read('layout.csv'))),72,'layout.csv')
    put('nested',sum(sum(str(n) in r['nested'].split('|') for r in read('layout.csv'))==n for n in c['prefix']),6,'layout.csv')
    proj=obj('verification/projection.json')
    put('S_half.force_visible',int(proj['residual_force_ratio']>1e-10)+int(proj['visible_refit_mm']>1e-8),2,'verification/projection.json')
    worker=obj('logs/worker_primary.json')
    put('visible.rejections',len(worker['negative']),13,'logs/worker_primary.json')
    put('visible.tie_tests',worker['artificial_ties'],3,'logs/worker_primary.json')
    put('templates.nonzero',336-len(worker['near_zero']),336,'verification/templates.csv')
    allrows('relabel_and_reverse','verification/permutation.csv',1009)
    allrows('direct_other','verification/nearest_direct.csv',672)
    a=read('cases.csv');q=read('verification/load_keys.csv');third=read('verification/third_load.csv')
    for group,n in [('healthy',1),('main',672),('interpolation',336)]:
        b=[r for r in a if r['scope']==group]
        need(len(b)==n,group)
        for l in c['loads']:
            put(group+'.direct_vs_update.'+l,sum(int(r['passed']) for r in q if r['scope']==group and r['load']==l),n,'verification/load_keys.csv')
        if group=='healthy':
            put('healthy.no_alarm',int(b[0]['alarm']=='0'),1,'healthy.csv')
        else:
            for name in ['alarm','unique_hit','top_hit','truth_in_group','valid_estimate']:
                put(group+'.'+name,sum(int(v[name]) for v in b),n,'cases.csv')
            put(group+'.third_improved',sum(int(r['improved']) for r in third if r['scope']==group),n,'verification/third_load.csv')
    for group,n in [('main',3),('interpolation',1)]:
        put(group+'.cutoff_full_groups',sum(v['scope']==group and float(v['difference'])<=float(v['tolerance']) for v in read('verification/budget_ties.csv')),n,'verification/budget_ties.csv')
    sample=read('selection.csv')
    ids=[r['member'] for r in sample];pick=[r['member'] for r in sample if r['ansys']=='1']
    need(len(ids)==len(set(ids))==9 and len(pick)==3,'rods')
    ref=stamp('verification/reference.npz')
    need(obj('ansys/summary.json')['reference_sha256']==ref and ref in obj('reassembly/summary.json')['source_hashes'].values(),'reference')
    re=read('reassembly/results.csv')
    need({(r['member'],float(r['rate']),r['load']) for r in re}==set(product(ids,c['rates'],c['loads'])),'reassembly keys')
    for k in ['u','uz','N','R']:
        put('independent.'+k,sum(int(r[k+'_pass']) for r in re),36,'reassembly/results.csv')
    for f in ['results.csv','direct.npz','totals.csv','failures.csv']:
        need(stamp('reassembly/'+f)==stamp('reassembly/thread_replay/'+f),'independent replay')
    ainc=read('ansys/increments.csv')
    need(len(ainc)==12 and {(r['member'],float(r['d']),r['load']) for r in ainc}==set(product(pick,c['rates'],c['loads'])),'MAPDL')
    for r in read('ansys/results.csv'):
        f='ansys/'+('totals' if r['metric']=='total' else 'increments')+'.csv'
        q=read(f);k=r['field']
        n=sum(int(v[k+'_pass']) for v in q)
        need(n==int(r['passed']) and len(q)==int(r['denominator']),f)
        put('MAPDL.'+r['metric']+'.'+k,n,len(q),f,'native_diagnostic' if k=='N_raw_N' else 'primary')
    put('MAPDL.native_rounding',sum(int(r['native_equals_rounded_N']) for r in read('ansys/rounding.csv')),4704,'ansys/rounding.csv')
    for v in read('ansys/failures.csv'):
        bad.append(dict(check='MAPDL.increment.N_raw_N',scope='native_diagnostic',key='/'.join([v[k] for k in ['member','d','load']]),error=v['error'],limit=v['limit'],evidence='ansys/failures.csv'))
    states=read('modal/states.csv');directions=read('modal/derivatives.csv')
    need({(r['member'],float(r['d']),int(r['order'])) for r in states if r['member']}==set(product(ids,c['rates'],range(1,7))),'modal states')
    need({(r['member'],float(r['d']),int(r['order'])) for r in directions}==set(product(ids,[0]+c['rates'],range(1,7))),'modal directions')
    put('modal.damaged.visible_pairs',sum(r['member']!='' and float(r['MAC'])>=.5 and float(r['MAC_margin'])>.05 and float(r['oriented_dot'])>0 for r in states),108,'modal/states.csv')
    for v in read('modal/results.csv'):
        put('modal.'+v['test'],int(v['passed']),int(v['n']),'modal/results.csv')
    for k in ['df','proj','dy']:
        put('modal.strict.'+k,sum(int(v[k+'_strict']) for v in directions),162,'modal/relative_flags.csv','relative_diagnostic')
    for v in read('modal/relative_flags.csv'):
        bad.append(dict(check='modal.strict.'+v['test'],scope='relative_diagnostic',key=v['key'],
            error=v['rel_error_fine'],limit='relative and convergence, modal/protocol.md',evidence='modal/relative_flags.csv'))
    need(Counter(r['check'] for r in bad)==Counter({r['check']:r['failed'] for r in results if r['failed']}),'failed keys')
    need(not read('verification/static_failures.csv') and not read('modal/failures.csv') and not read('reassembly/failures.csv'),'unexpected errors')
    hist=obj('logs/static_replay.json')
    put('replay.static_files',sum(stamp(p)==h for p,h in hist['same_files'].items()),13,'logs/static_replay.json')
    put('replay.cases',hist['case_count'],1009,'logs/static_replay.json')
    table('results.csv',results)
    table('failures.csv',bad,['check','scope','key','error','limit','evidence'])
    print('primary',sum(r['scope']=='primary' for r in results),'all rows',len(results),'diagnostic flags',len(bad))
    return dict(n=len(results),flags=len(bad),key_count=len({(r['scope'],r['key']) for r in bad}))

