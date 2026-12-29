"""O. Equal weight per grid. No new selection on the development set."""
from pressure_test import *
from itertools import product
def run(out,path,archive):
    assert_fresh(out)
    score=read(path/'responses.csv')
    assert not jread(path/'failures.json')
    env=read(path/'envelopes.csv')
    assert len(score)==2341*18 and len(env)==30*18*4
    vals=group(score,'model','arm','step')
    keep=group([q for q in score if q['group'].startswith('orig')],'model','arm','step')
    envby=group(env,'model','arm','step','dataset')
    main=[];single=[];pairs=[];curves=[];by={}
    for (t,a,r),rows in sorted(keep.items()):
        assert len(rows)==66
        for k,ii in sets.items():
            z=[rows[i] for i in ii]
            assert all(int(v['slot'])==j and int(v['bar_count'])>0 for v,j in zip(z,ii))
            d=dict(model=t,sample=meta(t)['cohort'],arm=a,step=r,dataset=k,n=len(z),ok=int(sum(col(z,'joint'))))
            for j in ['E','u','N','R','under_N','over_N','mae_N','absolute_axial_N']:d[j]=col(z,j).mean()
            w=z[np.argmax(col(z,'worst_N'))]
            d.update(max_E=max(col(z,'E')),peak_under_N=w['worst_N'],where=w['key'],member=w['worst_id'],
                     high_energy=max(col(z,'energy')),reversed=int(sum(col(z,'reversed'))))
            if k in ('local','regular'):
                q=envby[t,a,r,k];assert len(q)==2
                for e in q:
                    for n in ['n','wrong','wrong_sign','max_regret_N','mean_regret_N']:
                        d[e['direction']+'_'+n]=e[n]
                d.update(maxloss_N=max(col(q,'max_regret_N')),miss=int(sum(col(q,'wrong'))),avg_loss_N=sum(col(q,'sum_regret_N'))/sum(col(q,'n')))
            single.append(d);by[t,a,r,k]=d
    assert len(single)==len(by)==2160
    table(out/'by_grid.csv',single)
    for sample,tags in [('all',TAGS),('ID',ID),('large',LARGE)]:
        for k,r in product(sets,['1','2']):
            def take(a):return [by[t,a,r,k] for t in tags]
            for a in arms:
                z=take(a);d=dict(sample=sample,arm=a,step=r,dataset=k,grids=len(tags),ok=int(sum(col(z,'ok'))),n=int(sum(col(z,'n'))))
                for j in ['E','u','N','R','under_N','over_N','mae_N','absolute_axial_N']:d[j]=col(z,j).mean()
                v=z[np.argmax(col(z,'peak_under_N'))]
                d.update(max_E=max(col(z,'max_E')),peak_under_N=v['peak_under_N'],worst=v['model'],where=v['where'],member=v['member'],
                         high_energy=max(col(z,'high_energy')),reversed=int(sum(col(z,'reversed'))))
                if k in ('local','regular'):
                    for s in 'TC':
                        for c in ['n','wrong','wrong_sign']:d[s+'_'+c]=int(sum(col(z,s+'_'+c)))
                        d[s+'_meanloss_N']=col(z,s+'_mean_regret_N').mean()
                        d[s+'_maxloss_N']=max(col(z,s+'_max_regret_N'))
                    d.update(maxloss_N=max(col(z,'maxloss_N')),miss=int(sum(col(z,'miss'))),avg_loss_N=col(z,'avg_loss_N').mean())
                main.append(d)
            comparisons=[('full',a,target) for a in ('standard',original)]
            comparisons+= [('one',a,target) for a in ('old_bar_direct','mix_avg_direct','mix_bar_convex')]
            comparisons+= [('ref',original,a) for a in arms[2:-1]]
            for key,b,a in comparisons:
                before=take(b);after=take(a)
                metrics=['E','under_N','over_N','mae_N','absolute_axial_N','peak_under_N']
                if k in ('local','regular'):metrics+=['maxloss_N','miss','avg_loss_N']
                for m in metrics:
                    pairs.append(dict(sample=sample,dataset=k,step=r,contrast=key,before=b,after=a,metric=m,
                             **paired(tags,col(after,m)-col(before,m))))
    table(out/'summary.csv',main)
    table(out/'paired.csv',pairs)
    for a,r in product(arms,['1','2']):
        criteria={'all':lambda e:True,'other':lambda e:not e['group'].startswith('orig')}
        for key,which in criteria.items():
            rows=[q for q in score if q['arm']==a and q['step']==r and which(q)]
            curves.append(dict(set=key,arm=a,step=r,n=len(rows),hits=int(sum(col(rows,'joint'))),E=col(rows,'E').mean(),max_E=max(col(rows,'E')),
                max_u=max(col(rows,'u')),max_N=max(col(rows,'N')),max_R=max(col(rows,'R')),max_energy=max(col(rows,'energy'))))
    table(out/'transfer.csv',curves)
    if archive:
        # Identical fixed and previously fitted controls. Check across every available load.
        old=read(archive/'scores.csv');checks=[]
        for a,b in [('standard','standard'),('weights',original)]:
            for r in ['1','2']:
                y=[u for u in old if u['arm']==a and u['step']==r]
                z=[u for u in score if u['arm']==b and u['step']==r]
                assert len(y)==len(z)==2341
                assert all(all(v[k]==w[k] for k in ['key','slot','group','model','joint']) for v,w in zip(y,z))
                d=dict(original=a,rerun=b,step=r,n=len(y),joint_mismatch=int(sum(col(y,'joint')!=col(z,'joint'))))
                for j in ['E','u','N','R']:d['max_'+j]=max(abs(col(y,j)-col(z,j)))
                d['max_under_N']=max(abs(float(v['B_kN'])*1.e3-float(w['under_N'])) for v,w in zip(y,z) if w['under_N'])
                assert d['max_E']<1e-10 and d['max_under_N']<1e-5,d
                checks.append(d)
        table(out/'cross.csv',checks)
    for v in main:
        if v['sample']=='all' and v['dataset']=='local' and v['step']=='1':
            print(v['arm'],v['ok'],*(round(float(v[k]),8) for k in ('E','under_N','over_N','peak_under_N','avg_loss_N','maxloss_N')),v['miss'])
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--out',type=Path,required=True)
    c.add_argument('--source',type=Path,default=RES/'pressure_test')
    c.add_argument('--archive',type=Path,default=RES/'bounded_test')
    c.add_argument('--skip-cross',action='store_true')
    a=c.parse_args()
    run(a.out,a.source,None if a.skip_cross else a.archive)

