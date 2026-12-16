"""CLI for the pilot diagnostics. Default verifies stored data without updating any weights."""
from common import *
import argparse,subprocess

def verify_review():
    review=read('review/summary.json')
    for path,digest in review['sha256'].items():
        need(sha(ROOT/path)==digest,'review_digest:'+path)
    base=read('runs/range/result.json')
    split=read('review/free_range/result.json')
    curve=csvrows('review/free_range/curve.csv')
    need(len(curve)==50 and split['step']==1200 and split['best']==int(min(curve,key=lambda r:float(r['V']))['epoch'])
         and all(base[k]==split[k] for k in ('order_sha','init_sha','params','flags','loss','config_sha','index_sha','net_sha')),
         'review_control')
    v={t for t,g in read('index.json').items() if g['role']=='V'}
    cases={(t,f'C{i:02d}') for t in v for i in range(1,25)}
    scores=csvrows('review/scores.csv')
    values=csvrows('review/cases.csv')
    for label in ('range','masked_frozen','free_range'):
        for method in ('direct','basis'):
            rows=[r for r in values if (r['arm'],r['method'])==(label,method)]
            total,=[r for r in scores if (r['arm'],r['method'],r['subset'])==(label,method,'all')]
            avg=np.mean([[float(r[q]) for q in Q] for r in rows])
            need(len(rows)==len(cases)==144 and {(r['tag'],r['case']) for r in rows}==cases and
                 abs(avg-float(total['total']))<1.e-12,'review_cases')
            if method=='direct' and label!='masked_frozen':
                need(abs(avg-(base if label=='range' else split)['val'])<1.e-12,'review_V')
    mixed=csvrows('review/mixed.csv')
    eq=csvrows('review/equivalent.csv')
    need(len(mixed)==162 and cases.issubset({(r['tag'],r['case']) for r in mixed}) and
         all(float(r[k+'_'+q])<=review['consistency_tolerance'] for r in mixed for q in Q
             for k in ('FE','FE_vs_label','masked_frozen','free_range')),'mixed_review')
    need(len(eq)==12 and {(r['tag'],r['case']) for r in eq}=={(t,c) for t in v for c in ('C19','C06')}
         and len(csvrows('review/guards.csv'))==30 and len(csvrows('review/inference_cost.csv'))==12,'review_coverage')
    print('review verified separately: 1200 updates, V',split['val'],', 144 mixed pairs, 12 equivalent pairs')

def verify():
    selection=read('selection.json')
    audit=read('verification.json')
    need(audit["accepted_updates"]==10800 and sha(ROOT/'selection.json')==read("evaluation.json")["selection_sha"],'lock')
    for name in ('contract_checks','load_controls','renumber','renumber_trained'):
        need(all(r['passed']=='True' for r in csvrows(name+'.csv')),name)
    need(len(csvrows('contract_checks.csv'))==864,'contract')
    for role in 'TVBR': load(role)
    files=csvrows('snapshot_index.csv')
    for r in files:
        loc=RUNS/r['arm']/('e%03d'%int(r['epoch']))
        meta=read(loc/'meta.json')
        role=r['role']
        entry=meta if role=='V' else read(loc/(role+'.json'))
        need(sha(loc/(role+'.npz'))==entry['pred_sha'] and entry['weight_sha']==r['weight_sha']
             and sha(loc/'weights.pt')==r['weight_sha'] and len(entry['rows'])==int(r['states']),'snapshot:'+str(loc))
    need(len(files)==4*audit['snapshots'],'snapshots')
    need(all(r['fd_pass']=='True' for r in csvrows('direction_checks.csv')),'fd')
    need(all(r['converged']=='True' for r in csvrows('warm_start.csv')),'PCG')
    for arm in selection['arms']:
        result=read(RUNS/arm/'result.json')
        curve=csvrows(RUNS/arm/'curve.csv')
        need(len(curve)==result['epochs'] and int(curve[-1]['step'])==1200 and
             int(min(curve,key=lambda r:float(r['V']))['epoch'])==selection['locked'][arm],arm)
        need(result['order_sha']==sha(ROOT/(result['mode']+'_order.json')) and
             result['config_sha']==sha(ROOT/'config.json') and result['index_sha']==sha(ROOT/'index.json'),'config')
    print('verified',audit['accepted_updates'],'updates,',audit['snapshots'],'snapshots')
    for r in csvrows('best_scores.csv'):
        if r['role']=='V': print(r['arm'],r['epoch'],r['total'])
    if (ROOT/'review').exists():
        verify_review()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',nargs='?',default='verify',choices=['verify','all','post','review'])
    mode=parser.parse_args().mode
    stages=['contract','renumber','probe','train'] if mode=='all' else []
    if mode=='review':
        stages=['review_fit','review_checks']
    elif mode!='verify':
        stages+=['evaluate','linearity','warm','gradients','directions','checks','summary']
    for stage in stages:
        subprocess.run([sys.executable,'-B','-u',str(ROOT/(stage+'.py'))],cwd=ROOT,check=True)
    verify()
