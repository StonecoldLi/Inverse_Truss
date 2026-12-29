"""Nominal full fields for I's existing loads, and the three types of output after local change."""
from pressure_transfer import *
from itertools import product
def run(root,out):
    assert_fresh(out)
    keys=kindlist+['combined'];sg=['standard',original,local_only,target]
    raw=[];byst=[];fseries=[];sseries=[];pairs=[]
    for g in base:
        t=BR[g]['tag'];q0=dict(g=g,tag=t)
        tables={n:read(root/n/(g+'.csv')) for n in ('fields','envelopes','stations','models')}
        assert [len(v) for v in tables.values()]==[1024,80,1536,4]
        v=group(tables['fields'],'arm','step');u=group(tables['envelopes'],'arm','step','kind')
        z=group(tables['stations'],'arm')
        assert len(v)==8 and len(u)==40 and len(z)==4
        for arm,k in product(sg,keys):
            for step in ['1','2']:
                a=[r for r in v[arm,step] if k=='combined' or r['kind']==k];b=u[arm,step,k]
                assert len(b)==2 and len(a)==(128 if k=='combined' else 32)
                v0=dict(**q0,arm=arm,kind=k,step=step,n=len(a),hits=int(sum(col(a,'joint'))))
                for c in ['E','u','N','R','under_N','over_N','mae_N']:v0[c]=col(a,c).mean()
                v0.update(peak_E=max(col(a,'E')),peak_under_N=max(col(a,'peak_under_N')),peak_loss_N=max(col(b,'maxloss_N')),
                    wrong=int(sum(col(b,'wrong'))),judgements=int(sum(col(b,'count'))),
                    avg_loss_N=(col(b,'meanloss_N')@col(b,'count'))/sum(col(b,'count')))
                raw.append(v0)
            for mode in ['all','pure','M','G']:
                a=[r for r in z[arm,] if (k=='combined' or r['kind']==k) and (mode=='all' or mode==r['mode'])]
                assert len(a)==(128 if k=='combined' else 32)*(3 if mode=='all' else 1)
                s=dict(**q0,arm=arm,kind=k,mode=mode,n=len(a))
                for c in ('before','delta','after','rel'):
                    s[c]=int(sum(col(a,c)==1));s[c+'_open']=int(sum(col(a,c)==0))
                for c in ['active','Jactive','Jpass','Jfail','Jweak','Junknown','Jopen','Jabs','Jabs_undecided']:
                    s[c]=int(sum(col(a,c)))
                for c in ['initial_high_m','delta_high_m','after_high_m','rel_high','Jstep_high_m','Jrel_high']:
                    x=col(a,c)
                    s['avg_'+c]=x.mean();s['max_'+c]=max(x)
                byst.append(s)
    table(out/'fields_grid.csv',raw);table(out/'stations_grid.csv',byst)
    def avg(r,labels):
        out0=[]
        for key,values in group(r,*labels).items():
            assert len(values)==30
            e=dict(zip(labels,key))
            for name in values[0]:
                if name in ('g','tag') or name in e:continue
                vals=col(values,name)
                if name.startswith(('max_','peak_')):e[name]=max(vals)
                elif name.startswith('avg_') or name in ['E','u','N','R','under_N','over_N','mae_N']:e[name]=vals.mean()
                else:e[name]=int(sum(vals))
            out0.append(e)
        return out0
    fseries=avg(raw,['arm','kind','step'])
    sseries=avg(byst,['arm','kind','mode'])
    for d in [fseries,sseries]:
        for r in d:
            if r['kind']=='combined' and (r.get('step')=='1' or r.get('mode')=='all'):
                print(r['arm'],{k:v for k,v in r.items() if k in ('n','hits','E','under_N','wrong','peak_loss_N','before','after','delta','rel','Jactive','Jpass','max_rel_high','max_Jrel_high')})
    table(out/'fields.csv',fseries);table(out/'stations.csv',sseries)
    for label,bank,choice,measures in [('field',raw,['1','2'],['E','under_N','over_N','mae_N','peak_under_N','wrong','avg_loss_N','peak_loss_N']),
            ('station',byst,['all'],['before','delta','after','rel','avg_rel_high','max_rel_high','avg_Jrel_high','max_Jrel_high'])]:
        for a,b in [('standard',local_only),(original,local_only),(original,target)]:
            for c in choice:
                def take(arm):return [r for r in bank if r['arm']==arm and r['kind']=='combined' and (r.get('step',r.get('mode'))==c)]
                q,w=take(a),take(b)
                assert len(q)==len(w)==30 and [v['tag'] for v in q]==[v['tag'] for v in w]
                for k in measures:
                    pairs.append(dict(output=label,before=a,after=b,step=c,metric=k,
                                        **paired([v['tag'] for v in q],col(w,k)-col(q,k))))
    table(out/'pairs.csv',pairs)
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--root',type=Path,default=RES/'pressure_transfer')
    c.add_argument('--out',required=True,type=Path)
    a=c.parse_args()
    run(a.root,a.out)

