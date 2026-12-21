"""Read-only checks for P0 preservation, complete pairing, the raw-vector path and reported estimates."""
from design import *
from score_coeff import weights
def check_release():
    prior()
    assert read(P/'trigger.json')['old_D']==sha('D.json') and read('D.json')['selected']=='B11'
    slots=rows(P/'slots.csv');old=rows('healthy_slots.csv')
    assert len(slots)==len(old)==6500
    for i,(r,b) in enumerate(zip(slots,old)):
        assert all(r[k]==b[k] for k in ['tag','parent','stiffness_sha','state','slot','view'])
        assert r['key']==hc[i%50] and r['B11_key']==b['key'] and r['state']=='H'
        assert (r['force_sha']==b['force_sha'])==(i%50<38)
    assert len(rows(P/'ranks.csv'))==130 and all(r['B10_rank']==r['B1C_rank'] for r in rows(P/'ranks.csv'))
    for f in ['duplicates.csv','label_checks.csv']:
        records=rows(P/f)
        assert len(records)==1560 and {(r['tag'],r['key']) for r in records}==set(product(tr,hc[38:]))
    assert all(min(float(r[k]) for k in ('gap_free','gap_full','gap_B11_extra_free','gap_B11_extra_full'))>1e-8
               for r in rows(P/'duplicates.csv'))
    assert all(max(float(r[k]) for k in ('eq','N_recovery','R_recovery','check_u','check_N','check_R','check_F'))<1e-9
               for r in rows(P/'label_checks.csv'))
    prev=defaultdict(dict)
    for r in rows('batch_pairs.csv'):
        prev[int(r['seed']),int(r['Hplus_index'])][r['H']]=int(r['count'])
    total=Counter()
    for r in rows(P/'batch_pairs.csv'):
        s,i=int(r['seed']),int(r['HC_index'])
        draws={k:int(v) for k,v in (entry.split('=') for entry in r['B10_counts'].split('|'))}
        assert draws==prev.pop((s,i)) and sum(draws.values())==int(r['count'])
        assert tr[i//50]==r['tag'] and hc[i%50]==r['B1C'] and keys[i%50]==r['B11']
        total[s]+=int(r['count'])
    assert not prev and all(total[s]==320000 for s in seeds)
    assert len(rows(P/'learning.csv'))==600
    for s in seeds:
        n=str(P/f'runs/B1C_{s}');run=read(n+'.json')
        assert run['weights_sha']==sha(n+'.npz') and run['steps']==20000 and run['order_sha']==sha(f'orders/{s}.npz')
        for arm in ['B10','B11']:
            base=read(f'runs/{arm}_{s}.json')
            assert all(base[k]==run[k] for k in ('init_global','init_local','order_sha','steps'))
        curve=rows(n+'.csv')
        assert [int(l['step']) for l in curve]==list(range(100,20001,100))
        assert all(int(l['valid'])==612 and abs(.5*(float(l['template'])+float(l['primary']))-float(l['selection']))<1e-14 for l in curve)
        for m,q in [('best','selection'),('template_best','template')]:
            assert int(min(curve,key=lambda l:float(l[q]))['step'])==run[m]
    status=read(P/'pair_status.json')
    assert status['valid']==status['planned']==43740 and status['fixed_common']==4500 and not status['failures']
    for f,n in [('selection_checks.csv',54),('bound_check.csv',1080),('coefficient.csv',1080),('envelopes.csv',540),
                ('coverage.csv',378),('cache_checks.csv',9),('paired_effects.csv',1440)]:
        assert len(rows(P/f))==n,f
    assert all(r['planned']==r['common']==r['all3'] and int(r['new_fail'])==0 for r in rows(P/'coverage.csv'))
    # Independent arithmetic from the three channels, pairing by physical key and seed.
    raw={};data={}
    for t in dv:
        new=rows(P/'scores'/(t+'.csv'))
        assert len(new)==486 and all(r['valid']=='1' for r in new)
        assert {(r['mode'],int(r['seed']),r['key']) for r in new}==set(product(['fixed','best','template_best'],seeds,evalkeys))
        if t not in sel:continue
        for r in new+rows('scores/'+t+'.csv'):
            if r['arm'] not in ('B10','B1C','B11') or r['mode']!='fixed' or r['key'] not in inner:continue
            ix=(t,int(r['seed']),r['arm'],r['key'])
            assert r['valid']=='1' and r['step']=='20000' and ix not in raw
            raw[ix]=sum(float(r[q]) for q in Q)/3
            data[ix]=r
    assert len(raw)==648
    estimates=rows(P/'paired_effects.csv')
    for r in estimates:
        if r['scope']!='ID' or r['q']!='E' or r['group']!='inner':continue
        a,b=r['contrast'].split('-')
        ss=seeds if r['seed']=='mean' else [int(r['seed'])]
        diffs=[raw[t,s,a,k]-raw[t,s,b,k] for t,s,k in product(sel,ss,inner)]
        assert abs(np.mean(diffs)*100-float(r['delta_pp']))<1e-11
    # Direct layerwise gate computation for one graph in each family, all seeds.
    deviations=[]
    for t in [f'dev_{f}_S3_01' for f in ['F1','C1','C2']]:
        x=dev.inputs(t,inner);Y=dev.targets(t,inner);G=graph(x)
        for info,w in weights():
            if info['mode']!='fixed':continue
            pred=prediction(x,G,x['F'],w,explicit=True)
            for j,k in enumerate(inner):
                ref=data[t,info['seed'],'B1C',k]
                for q,z,d in zip(Q,pred,o.FLOOR):
                    e=norm(z[j]-Y[q][j])/max(norm(Y[q][j]),d)
                    deviations.append(abs(e-float(ref[q])))
    assert len(deviations)==108 and max(deviations)<1e-10
    print('B1C verified. 960000 draws, 43740 records, 648 primary scores, 108 channel checks. Max delta',max(deviations))
if __name__=='__main__':check_release()

