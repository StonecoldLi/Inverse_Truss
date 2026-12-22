"""Offline audit. Freeze all four submissions BEFORE opening any scoring keys."""
from collections import defaultdict
from scipy.integrate import quad
import math
def key(q):return q['g'],int(q['row'])
def parts(s):return set(s.split('|'))-{''}
def mean(q):return float(np.mean(q)) if q else ''
def total(ds,k):
    v=[q[k] for q in ds if q[k]!='']
    need(len(v) in (0,len(ds)),('mixed availability',k))
    return sum(map(int,v)) if v else ''
def quant(ds,k,x):return float(np.percentile([float(q[k]) for q in ds],x)) if ds and ds[0][k] else ''
def validate_fixed(qs):
    ref={(q['g'],int(q['row']),q['method']):q for q in qs}
    delta=[];extra=[]
    for g in graphs:
        with np.load(old('registry/'+g+'.npz'),allow_pickle=False) as w:
            names=w['member_ids'];templates=w['T'];rho=w['rho']
        with np.load(old('replay/'+g+'.npz'),allow_pickle=False) as w:
            need(set(w)==FIELDS,'delta packet')
            sig=w['sigma_mm']*np.sqrt(2);v=w['delta_mm']/sig[:,None,:]
        ev=np.load(frozen('evidence/'+g+'.npy'),allow_pickle=False)
        for meth,k in [('A0','a0')]+([('A1','adv')] if int(g)<25 else []):
            with np.load(old(k+'/'+g+'.npz'),allow_pickle=False) as w:h={t:w[t] for t in ('score','d','top','group')}
            worst=0.;amp=0.;matches=0;changes=0
            for j in range(len(v)):
                r=ref[g,j,meth]
                worst=max(worst,abs(float(r['score'])-h['score'][j]))
                ix=h['top'][j];ix=ix[ix>=0]
                amps=[float(k) for k in r['amplitudes'].split('|') if k]
                if len(ix):
                    m={name:d for name,d in zip(r['top'].split('|'),amps)}
                    if set(m)==set(names[ix]):
                        amp=max(amp,max(abs(h['d'][j,l]-m[t]) for l,t in enumerate(names[ix])))
                top='|'.join(names[ix])
                if int(r['group_n'])==h['group'][j] and r['top']==top:matches+=1
                if set(names[ix])!=parts(r['top']) or int(r['group_n'])!=h['group'][j]:changes+=1
            delta.append(dict(g=g,method=meth,n=len(v),same_order=matches,changed_set_or_tie=changes,
                              max_score_diff=worst,max_d_diff=amp))
        # Independent adaptive integration in d (no c-domain quadrature, no likelihood cutoff).
        # Always check the first unique case and the row with the largest posterior peak for the graph.
        unique=[j for j in range(len(v)) if ref[g,j,'A0']['first']]
        cases=sorted(set([unique[0],max(unique,key=lambda j:max(ev[j]))]))
        for j in cases:
            p=ref[g,j,'A0'];i=np.flatnonzero(names==p['first'])[0]
            t=templates[i]/sig[j];a=float(np.sum(t*t));b=float(np.sum(t*v[j]));r=float(rho[i])
            c=np.clip(b/a if a else 0.,0.,.8/(1-.8*r));d=float(c/(1+r*c));peak=b*c-.5*a*c*c
            def likelihood(x):
                u=x/(1-r*x)
                return math.exp((u-c)*(b-.5*a*(u+c)))
            scale=1/((1+r*c)**2*max(1.,math.sqrt(a),abs(b-a*c)))
            # Continue geometric subdivision to the boundaries. A single interval
            # after 12 local widths can miss the tail at a steep endpoint.
            grid=set([d]+[d+side*2.**k*scale for side in (-1,1) for k in range(50)
                          if 2.**k*scale<.8])
            def integrate(end):
                return quad(likelihood,0.,end,points=sorted(q for q in grid if 0.<q<end),epsabs=1.e-14,epsrel=1.e-10,limit=300)[0]
            area=integrate(.8)
            err=abs(peak+np.log(area/.8)-ev[j,i])
            cdf=max(abs(integrate(float(p[k]))/area-target) for k,target in [('lo',.025),('hi',.975)])
            need(err<1.e-6 and cdf<1.e-6,(g,j,err,cdf))
            extra.append(dict(g=g,row=j,member=names[i],log_evidence_error=err,cdf_error=cdf))
    table('replay_checks.csv',delta)
    table('adaptive_checks.csv',extra)
    q0=[t for t in delta if t['method']=='A0']
    q1=[t for t in delta if t['method']=='A1']
    checks={'adaptive_n':len(extra),'adaptive_log_error':max(t['log_evidence_error'] for t in extra),
         'adaptive_cdf_error':max(t['cdf_error'] for t in extra)}
    for meth,ds in [('A0',q0),('A1',q1)]:
        checks[meth]=dict(n=sum(t['n'] for t in ds),same_order=sum(t['same_order'] for t in ds),
          changed_set_or_tie=sum(t['changed_set_or_tie'] for t in ds),max_score_diff=max(t['max_score_diff'] for t in ds),
          max_d_diff=max(t['max_d_diff'] for t in ds))
    return checks

def summary():
    files=[frozen(name+'.csv') for name in ('base','11','29','47')]
    cases={key(q):q for q in read(old('private/cases.csv'))}
    split={r['g']:r for r in read(old('split.csv'))}
    need(len(cases)==6211 and len(split)==55,'frozen groups')
    base=read(files[0])
    need(len(base)==22408,'base size')
    checks=validate_fixed(base)
    ref={key(q):q for q in base if q['method']=='A0'}
    allsummary=[];allintegrals=[];errors=[];audit_keys=[]
    for path in files:
        qs=base if path==files[0] else read(path)
        if path!=files[0]:
            need(len(qs)==4381*5,'NN role keys')
            cp={(q['method'],q['g'],q['row'],q['eval_fold']):q for q in qs}
            for q in qs:
                if q['method']=='PairP':
                    t=cp['PairC',q['g'],q['row'],q['eval_fold']]
                    need(q['candidates']==t['candidates'] and q['pair_count']==t['pair_count'],'budget')
                if q['method'] in ('C95','C99'):
                    p=ref[key(q)]
                    need(all(q[k]==p[k] for k in ('score','group_n','tol_ok','prob','lo','hi','top','rate','candidates')) and
                         q['fallback']=='1','dynamic replay')
        levels=defaultdict(list);ints=defaultdict(list)
        for q in qs:
            g,j=key(q);c=cases[g,j]
            k=q['method']
            need(int(q['candidates'])<=int(split[g]['members']),'screen overflow')
            if q['prob']:
                need(0.<=float(q['prob'])<=1. and float(q['convergence'])<=1.e-7,'evidence error')
                if q['lo']:
                    need(float(q['interval_error'])<=1.e-7 and 0.<=float(q['lo'])<=float(q['hi'])<=.8,'CDF error')
                ints[k].append(q)
            if c['pool']=='fit' or c['noise']=='clean' or q['eval_fold'] not in ('-1',c['fold']):continue
            scope=c['kind']
            if scope=='single':
                u=float(c['d'])
                scope='primary' if u in (.1,.25) else ('strong' if u in (.5,.8) else 'continuous')
            elif scope=='bias':
                scope='bias_'+c['effect']+('_healthy' if not c['member'] else '_damage')
            t=parts(c['member']+'|'+c['member2'])
            scr=parts(q['screen'])
            if int(q['candidates'])==int(split[g]['members']):actual=True
            else:actual=t<=scr
            offered=parts(q['nom_screen']) if q['nom_n'] else scr
            q.update(proposed=int(t<=offered) if t and (q['nom_n'] or q['screen'] or q['candidates']=='0') else '',
                     retained=int(actual) if t else '',target=int(bool(t)),unique_pair=int(bool(q['pair_first'])))
            levels[(q['seed'],k,c['pool'],c['noise'],scope)].append(q)
            if g=='25' and j==6:
                audit_keys.append({f:q[f] for f in ('g','row','seed','method','screen','nom_screen','cap_short','fallback',
                          'proposed','retained','top','first','rate','pair_first','pair_rates','score','tail_prob')})
        for k,v in ints.items():
            iv=[q for q in v if q['interval_error']]
            allintegrals.append(dict(method=k,seed=v[0]['seed'],scope=v[0]['prob_scope'],n=len(v),
                candidates=total(v,'candidates'),n64=sum(q['order']=='64' for q in v),max_log_err=max(float(q['convergence']) for q in v),
                intervals=len(iv),max_cdf_err=max(float(q['interval_error']) for q in iv),median_ms=quant(v,'prob_ms',50),
                p95_ms=quant(v,'prob_ms',95)))
        for (seed,k,pool,noise,scope),v in sorted(levels.items()):
            rev=[int(t['remapped']) for t in v if t['remapped']]
            diff=[abs(float(t['amplitude_change'])) for t in v if t['amplitude_change']]
            allsummary.append(dict(seed=seed,method=k,pool=pool,noise=noise,scope=scope,n=len(v),actual_bars=total(v,'candidates'),
                clipped=total(v,'clipped'),uncapped_ratio_max=max(float(q['uncapped_max']) for q in v) if v[0]['uncapped_max'] else '',
                short_rows=sum(int(q['candidates'])<10 for q in v),
                pairs=total(v,'pair_count'),unique_pair=total(v,'unique_pair') if k.startswith('Pair') else '',
                proposal_n=total(v,'nom_n'),insufficient=total(v,'cap_short'),fallback=total(v,'fallback'),
                proposal_hit=total(v,'proposed'),actual_hit=total(v,'retained'),
                tail_p50=quant(v,'tail_prob',50),tail_p95=quant(v,'tail_prob',95),both_unique=len(rev),changed=sum(rev),
                same_first=len(diff),mean_abs_amplitude_change=mean(diff),median_ms=quant(v,'ms',50),p95_ms=quant(v,'ms',95),
                median_proposal_ms=quant(v,'proposal_ms',50),median_refit_ms=quant(v,'refit_ms',50),median_prob_ms=quant(v,'prob_ms',50)))
    table('diagnostics.csv',allsummary)
    table('integration.csv',allintegrals)
    table('g25r6.csv',audit_keys)
    jsonout('reconciliation.json',checks)
    return dict(rows=len(allsummary),integrals=len(allintegrals),examples=len(audit_keys),**checks)
