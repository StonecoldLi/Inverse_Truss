from supplement import *
def run(out):
    t=df('confirm/states')
    fields=['g','slot','key','level']
    x=df('measurement/states')
    z=x[x.step==4].sort_values(fields).set_index(fields,drop=False)
    t=t.sort_values(fields).set_index(fields,drop=False)
    assert len(t)==12750 and t.index.is_unique and t.index.equals(z.index)
    worst=[]
    for k in 'uNR':
        for a,b in [(k+'_abs',k+'_abs'),(k+'_cap4',k+'_new_cap')]:
            err=abs(t[a]-z[b])
            worst.append(dict(key=a,changed=int((err!=0).sum()),max_abs=err.max()))
    save(out,'confirm_repeat',worst)
    m=t[[q+'_active' for q in 'uNR']].all(axis=1)
    cap=t[[q+'_relative_cap' for q in 'uNR']].max(axis=1)
    prior=z[[q+'_new_relcap' for q in 'uNR']].max(axis=1)
    true=t[[q+'_rel' for q in 'uNR']].max(axis=1)
    extra=df('confirm/extra')
    rows=[]
    for k,y in split(t):
        mask=t.index.isin(y.index)
        a=mask&m
        stats=extra[extra.tag.isin(y.tag)]
        v=dict(sample=k,n=len(y),common=a.sum(),old2=(a&(prior<=.02)).sum(),new2=(a&(cap<=.02)).sum(),
            false2=(a&(cap<=.02)&(true>.02)).sum(),old7=(a&(prior<=1.e-7)).sum(),new7=(a&(cap<=1.e-7)).sum(),
            false7=(a&(cap<=1.e-7)&(true>1.e-7)).sum(),actual7=(a&(true<=1.e-7)).sum(),
            max_after=cap[a].max(),max_before=prior[a].max(),extra_sec=stats.measured_extra_s.median(),
            cycle=stats.extra_cycle_s.median(),state=stats.check5_s.median(),max_extra=stats.measured_extra_s.max())
        for comp in 'uNR':
            for f in ['','5']:
                v['miss_'+comp+f]=int((y[comp+'_abs'+f]>y[comp+'_cap'+f]).sum())
        rows.append(v)
    save(out,'confirm',rows)
    cols=['g','level','members','key','R_norm','R_rel','R_abs','R_difference','R_cap5','R_cap4','R_cap','R_relative_cap']
    sample=t[m&(prior>.02)][cols].copy()
    sample['bound_before']=prior[m&(prior>.02)]
    sample['bound_after']=cap[m&(prior>.02)]
    save(out,'confirm_cases',sample)
    print(rows[0])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

