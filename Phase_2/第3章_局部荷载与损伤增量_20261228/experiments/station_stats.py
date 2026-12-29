"""Summarize measured upper-node problems. No pooling repeats as independent structures."""
from common import *
def run(out):
    key=RES/'station'
    ss=read(key/'assess.csv')
    overall=[*sorted({r['family'] for r in ss}),'grids','all']
    fields='ok unique near close wrong wrongstrict same clip missP missZ missR holdout badsel raw_weak uniform_weak median_weak selected_weak num01 num6 fail6 fail01'.split()
    peaks='capP capZ capR errP errZ errR err_sel_um check_all_um bound_um lost_um'.split()
    vals={}
    for r in read(key/'structures.csv'):
        t=r['g']
        src=key/'models'
        ref=read(src/(t+'_ref.csv'))
        pr=read(src/(t+'_pred.csv'))
        idx=np.array([int(x['member']) for x in ref])
        assert np.array_equal(idx,np.arange(1,len(idx)+1))
        assert len(pr)==len(idx)*3
        norm1=col(ref,'best0_um');uni=col(ref,'uniform0_um');rho=col(ref,'rho')
        assert (uni<=norm1*(1+1.e-10)+1.e-13).all()
        vals[t]={0:np.vstack([rho,norm1,uni,col(ref,'median0_um'),col(ref,'best_single0_um')])}
        for (s,),rows in group(pr,'step').items():
            assert np.array_equal(idx,[int(x['member']) for x in rows])
            vals[t][int(s)]=np.vstack([col(rows,'ratio'),col(rows,'bound10_um'),col(rows,'over99'),col(rows,'Zmax'),col(rows,'bZ'),col(rows,'strict')])
    report=[]
    for fam in overall:
        subset=[r for r in ss if r['family']==fam or fam=='all' or (fam=='grids' and r['family']!='TR')]
        for (s,d),rows in group(subset,'step','drop').items():
            z=dict(scope=fam,s=int(s),d=float(d),parents=len(rows),bars=sum(int(r['m']) for r in rows),
                positions=sum(int(r['m'])*int(r['loads']) for r in rows),channels=sum(int(r['checks']) for r in rows))
            for k in fields:z[k]=sum(int(r[k]) for r in rows)
            for k in peaks:z['max_'+k]=max(float(r[k+'_max']) for r in rows)
            c=float(d)
            arrays=[vals[u['g']] for u in rows]
            rho,mx,uni,med,point=np.column_stack([v[0] for v in arrays])
            fraction,limit,cp,zpeak,bz,unq=np.column_stack([v[int(s)] for v in arrays])
            assert len(mx)==z['bars']
            signal=(zpeak>bz)
            safe=signal & (cp>0)
            z['nonzero_z']=int(signal.sum())
            z['safe99']=int(safe.sum())
            z['safe_strict']=int(((unq>0)&signal).sum())
            z['unsafe99']=int((safe&((fraction<.99)|(mx==0))).sum())
            z['near_much_smaller']=int(((mx>0)&(mx*float(d)/(1.-rho*float(d))<1e-10)).sum())
            scale=c/(1.-c*rho)
            for tag,data in [('best',mx),('uniform',uni),('median',med),('point',point),('choice',mx*fraction)]:
                y=data*scale
                z[tag+'_p50_um']=float(np.median(y));z[tag+'_p90_um']=float(np.quantile(y,.9));z[tag+'_max_um']=float(y.max())
                z[tag+'_below']=int(sum(y<np.sqrt(2)*1.25))
            assert z['raw_weak']==z['best_below'] and z['uniform_weak']==z['uniform_below'] and z['selected_weak']==z['choice_below']
            z['best_zero']=int(sum(mx==0))
            z['gain_ge2']=int(sum((mx>=uni*2)&(mx>0)))
            z['median_improve_um']=float(np.median((mx-uni)*scale))
            z['median_10limit_um']=float(np.median(limit))
            z['p05_gain_fraction']=float(np.quantile(fraction[mx>0],.05))
            report.append(z)
    table(out/'stations.csv',report)
    assert len(vals)==40 and len([r for r in report if r['scope']=='all' and r['bars']==54790])==15
    for r in report:
        if r['scope']=='all' and r['d']==.10:print(*(r[k] for k in ['s','best_below','unique','close','near','safe99','unsafe99','near_much_smaller','wrong','num01','num6','badsel','holdout','max_bound_um']))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path)
    run(cli.parse_args().out)

