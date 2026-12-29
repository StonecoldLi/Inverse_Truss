"""Per-component performance of the projected residual bound. Treat the
maximum over all requested free components as the decision for a load."""
from supplement import *
def run(out):
    m=df('measurement/states')
    b=df('measurement/blocks')
    assert len(m)==38250 and len(b)==3000 and b.n.sum()==12750
    fields=['g','slot','key','level','step']
    z=df('bounded_test/states')
    m=m.sort_values(fields).set_index(fields,drop=False)
    z=z.sort_values(fields).set_index(fields,drop=False)
    assert z.index.equals(m.index) and m.index.is_unique
    same=[]
    for col in ['u_abs','N_abs','R_abs','sta_ref_um','sta_hat_um','sta_maxerr_um','u_active','N_active','R_active']:
        diff=abs(z[col].to_numpy()-m[col].to_numpy())
        same.append(dict(field=col,equal=int(sum(diff==0)),n=len(diff),max_abs=max(diff)))
    save(out,'same_prediction',same)
    assert max(e['max_abs'] for e in same if e['field'].endswith('active'))==0
    stats=[];actual=[];adapt=[]
    for step,r in m.reset_index(drop=True).groupby('step'):
        for group0,a in split(r):
            good=a[[k+'_active' for k in 'uNR']].all(axis=1)
            values=a[[k+'_rel' for k in 'uNR']].max(axis=1)
            s=dict(step=step,sample=group0,n=len(a),channels=a.all_channels.sum(),
                  energy_miss=a.energy_breach.sum(),row_miss=a.row_misses.sum(),max_ratio=a.row_max_ratio.max(),
                  common=good.sum(),actual2=(good&(values<=.02)).sum(),actual7=(good&(values<=1.e-7)).sum(),
                  max_um=a.sta_maxerr_um.max(),bound_median_um=a.sensor_cap_um.median(),
                  max_bound_um=a.sensor_cap_um.max(),global_peak_um=a.u_old_cap.max()*1.e6)
            for method in ['old','new']:
                q=a[[k+'_'+method+'_relcap' for k in 'uNR']].max(axis=1)
                s[method+'_prove2']=(good&(q<=.02)).sum()
                s[method+'_prove7']=(good&(q<=1e-7)).sum()
                s[method+'_false2']=(good&(q<=.02)&(values>.02)).sum()
                s[method+'_false7']=(good&(q<=1.e-7)&(values>1.e-7)).sum()
                for key in 'uNR':
                    bound=a[key+'_'+method+'_cap']
                    s[key+'_'+method+'_miss']=(a[key+'_abs']>bound).sum()
            stats.append(s)
            for eps in [1.e-2,1.e-4,1.e-6,1.25*np.sqrt(2.)]:
                ok=a.sta_maxerr_um<=eps
                p=a.sensor_cap_um<=eps
                actual.append(dict(sample=group0,step=step,tol=eps,n=len(a),exact=ok.sum(),
                      old=(a.u_old_cap*1e6<=eps).sum(),new=(a.u_new_cap*1e6<=eps).sum(),
                      via_rows=p.sum(),false_accept=(p&~ok).sum(),unconfirmed=(~p).sum(),
                      unconfirmed_but_ok=(~p&ok).sum(),peak_accepted=a[p].sta_maxerr_um.max()))
    save(out,'sensor_stats',stats);save(out,'sensor_absolute',actual)
    for tol in [1.e-2,1.e-4,1.e-6,1.25*np.sqrt(2)]:
        y=b.copy();y['stop']=0;y['actual']=np.nan
        for s in [1,2,4]:
            v=(y.stop==0)&(y['b'+str(s)]<=tol)
            y.loc[v,'stop']=s;y.loc[v,'actual']=y.loc[v,'a'+str(s)]
        for sample,t in split(y):
            rec=dict(sample=sample,tol=tol,blocks=len(t),n=t.n.sum(),peak_accepted=t.actual.max(),
                     false_accept=(t.actual>tol).sum())
            for s,tag in [(1,'one'),(2,'two'),(4,'four'),(0,'open')]:
                rec['blocks_'+tag]=(t.stop==s).sum()
                rec['loads_'+tag]=t[t.stop==s].n.sum()
            adapt.append(rec)
    save(out,'sensor_steps',adapt)
    for r in stats:
        if r['sample']=='all':print('Estimate',*(r[k] for k in ['step','n','channels','row_miss','energy_miss','max_ratio','common','actual2','new_prove2','new_prove7','max_um','max_bound_um']))
    for r in adapt:
        if r['sample']=='all':print('Decision',*(r[k] for k in ['tol','blocks_one','blocks_two','blocks_four','blocks_open','false_accept','peak_accepted']))
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

