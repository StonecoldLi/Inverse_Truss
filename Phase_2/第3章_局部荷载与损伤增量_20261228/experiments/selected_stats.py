"""Verification and paired medians for the supplemental preparation experiment."""
from supplement import *
def run(out):
    out.mkdir(parents=True,exist_ok=True)
    y=df('time_selected/raw');z=df('time_selected/checks');a=df('time_selected/cancellation')
    assert y.groupby(['tag','output','method']).cycle.nunique().min()>=7
    assert a.maxerr.max()<1.e-11 and len(a)==12 and len(z)==160 and z.tag.nunique()==40
    p=y.groupby(['tag','output','method']).ms.median().unstack().reset_index()
    p['ratio']=p.dual/p.selected;p['change']=p.dual-p.selected
    save(out,'selected_individual',p)
    stats=[]
    for o,g in p.groupby('output'):
        for fam,s in split(g):
            m=s.set_index('tag')
            test=z[(z.output==o)&(z.tag.isin(m.index))&(z.method=='selected')]
            base=z[(z.output==o)&(z.tag.isin(m.index))&(z.method=='dual')]
            assert len(test)==len(base)==len(m)
            h=paired(m.ratio);b=paired(m.change)
            stats.append(dict(sample=fam,output=o,n=len(s),dual=median(s.dual),selected=median(s.selected),
                ratio=h['median'],lo=h['median_lo'],hi=h['median_hi'],faster=b['positive'],slower=b['negative'],
                mean=b['mean'],meanlo=b['lo'],meanhi=b['hi'],meddiff=b['median'],medlo=b['median_lo'],medhi=b['median_hi'],
                ok=test.ok.sum(),base_ok=base.ok.sum(),ratio_min=s.ratio.min(),ratio_max=s.ratio.max(),
                diff=test.abspeak.max(),rel=test.global_rel.max(),rho=test.rho_maxdiff.max(),max_R=test.max_active_rel.max(),
                share=median(test.fraction),max_share=test.fraction.max(),max_num=test.selected.max()))
    save(out,'selected',stats)
    for r in stats:print(*(r[k] for k in ['sample','output','ok','ratio','lo','hi','faster','diff']))
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

