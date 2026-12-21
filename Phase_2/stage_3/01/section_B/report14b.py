"""Stratified descriptive tables. Do not resample a one-parent stratum."""
from plan14b import b,HERE,ROOT,Q,np,SEEDS

def vals(rows,k):
    return np.array([float(r[k]) for r in rows],float)

def describe(rows,kind,scope,seed):
    common = [r for r in rows if int(r['common'])]
    assert len(common)==len(rows) and common, 'inspect missing/failed paired keys before aggregation'
    tags = sorted({r['tag'] for r in common})
    out = dict(metric=kind,scope=scope,seed=seed,parents=len(tags),planned=len(rows),
               common=len(common),failures=len(rows)-len(common))
    def av(k):
        return np.mean(vals(common,k))
    for q in 'EuNR':
        a = vals(common,q)
        out[q+'_mean'] = np.mean(a)
        out[q+'_median'] = np.median(a)
        out[q+'_p95'] = np.quantile(a,.95)
        out[q+'_parent_p95'] = np.quantile([np.mean(vals([r for r in common if r['tag']==t],q))
                                             for t in tags],.95)
        if q=='E':
            continue
        for k in ('RMSE','abs','norm','pred_norm'):
            out[q+'_'+k+'_mean'] = av(q+'_'+k)
        for k in ('near','hit2','hit99','joint'):
            out[q+'_'+k] = int(vals(common,q+'_'+k).sum())
        if kind=='HL-LH':
            for k in ('FE_change_rel','pred_change_rel','amp_ratio','cos'):
                out[q+'_'+k+'_mean'] = av(q+'_'+k)
    for k in ('hit2','hit99','joint'):
        out['all_'+k] = sum(all(int(r[q+'_'+k]) for q in Q) for r in common)
    if kind!='HL-LH':
        for k in ('equil','constitutive','reaction','critical_MAE','critical_mean_signed'):
            out[k+'_mean'] = av(k)
    return out

def output():
    totals,delta = b.rows(ROOT/'section_swap.csv'),b.rows(HERE/'deltas.csv')
    assert len(totals)==54 and len(delta)==27
    rows = []
    for kind,A in [('total',totals),('LH',[r for r in totals if r['setting']=='LH']),
                   ('HL',[r for r in totals if r['setting']=='HL']),('HL-LH',delta)]:
        groups = [('all',A)]
        for k in ('family','scale','tag'):
            for v in sorted({r[k] for r in A}):
                groups.append((v,[r for r in A if r[k]==v]))
        groups.append(('unequal_length',[r for r in A if r['family'] in ('C1','C2')]))
        for label,G in groups:
            for s in SEEDS:
                rows.append(describe([r for r in G if int(r['seed'])==s],kind,label,s))
            # Means are equal-seed/parent weighted (complete crossed cells).
            # Quantiles in this row describe keys or parent means, not a seed ensemble.
            rows.append(describe(G,kind,label,'all'))
    return rows

if __name__=='__main__':
    rows=output()
    b.table(HERE/'summary.csv',rows)
    for r in rows:
        if r['scope'] in ('all','F1','C1','C2','unequal_length') and r['seed']=='all' and r['metric'] in ('total','HL-LH'):
            print(r['scope'],r['metric'],r['common'],[round(float(r[k])*100,5) for k in
                  ('E_mean','u_mean','N_mean','R_mean','E_parent_p95')])
            if r['scope']=='all':
                for q in Q:
                    print(q,[float(r[q+'_'+k]) for k in ['median','p95','RMSE_mean']])
