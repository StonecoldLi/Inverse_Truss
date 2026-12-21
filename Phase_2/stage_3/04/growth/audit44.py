"""04.4 read-only evidence check. No optimiser, data generation or model selection."""
from pathlib import Path
import sys
G=Path(__file__).resolve().parent
sys.path.insert(0,str(G.parent))
from base04 import *
sys.path.insert(0,str(S/'03'))
import engine03 as e
A=S/'03'
seeds=(11,29,47)
templates=[f'C{i:02d}' for i in range(1,31)]
channels=('u','N','R')
def snapshot():
    # The P1 record appends to RESULTS. Keep the preceding release verifiable.
    for k in ('manifest.csv','RESULTS.md'):
        p=G/('prior_'+k)
        if not p.exists():write(p,(R/k).read_bytes())
    assert sha(G/'prior_manifest.csv')=='6af08430a80a0e2835d55ef043cddbaf5dd9a29d38ed6b1610d3607477756a62'
    prior=index(read(G/'prior_manifest.csv'),'path')
    assert sha(G/'prior_RESULTS.md')==prior['RESULTS.md']['sha256']
    # The only erratum inside the archived prefix is the rounded best-step M value.
    published=(G/'prior_RESULTS.md').read_bytes()
    assert published.count(b'M 18.771%')==1
    assert (R/'RESULTS.md').read_bytes().startswith(published.replace(b'M 18.771%',b'M 18.770%',1))
    for k in ('direct_heads.csv','selection_replay.csv','D.json','scale_split.csv','s_replay.csv',
              'condition/threshold.csv','gate04.json','order_pass.json','decision.md'):
        assert sha(R/k)==prior[k]['sha256']
    assert js(R/'gate04.json')['passed'] and js(R/'D.json')['preferred_06']=='S'
    assert js(R/'order_pass.json')['checked']==960000
    assert sha(A/'manifest.csv')==js(R/'s_replay.json')['manifest_03_sha256']
    files=index(read(A/'manifest.csv'),'path')
    for k in ['train_fixed.csv','summary.csv','performance.csv','runs.csv','healthy_slots.csv','fit03.py','review03.py','engine03.py',
              'model03.py','far_bounds.csv','bounds_gate.json','decision.md','coeff_control/decision.md',
              'capacity_control/decision.md','long_control/decision.md']:
        assert sha(A/k)==files[k]['sha256'],k
    return files

def read_heads(files):
    selected=index([a for a in read(R/'direct_heads.csv') if a['preferred']=='1'],'seed')
    runs=index([a for a in read(A/'runs.csv') if a['arm']=='B11'],'seed')
    replay=index([a for a in read(R/'selection_replay.csv') if a['arm']=='S'],'seed','step')
    assert len(selected)==len(runs)==3 and len(replay)==600
    arrays={};budgets=[]
    for s in seeds:
        ss=str(s);a=selected[ss];r=runs[ss];stem=f'runs/B11_{s}'
        assert a['distribution']=='S' and a['step']==r['steps']==r['fixed']=='20000'
        assert a['model']=='B11' and a['state']=='H' and a['slots']=='H+' and a['index0']=='199'
        assert (R/a['weights']).resolve()==A/(stem+'.npz')
        assert sha(R/a['weights'])==a['weights_sha']==r['weights_sha']==files[stem+'.npz']['sha256']
        with np.load(R/a['weights'],allow_pickle=False) as z:
            assert int(z['step'])==20000
            arrays[s]=[z[f'w{i}'][199] for i in range(9)]
        assert sha(A/(stem+'.csv'))==files[stem+'.csv']['sha256']
        hist=read(A/(stem+'.csv'))
        assert [int(h['step']) for h in hist]==list(range(100,20001,100))
        for h in hist:
            assert h['arm']=='B11' and h['seed']==ss and h['valid']=='612'
            rec=replay[ss,h['step']]
            for k in ['template','primary','selection']:assert abs(float(h[k])-float(rec[k]))<1.e-12
            assert abs(float(h['selection'])-.5*(float(h['template'])+float(h['primary'])))<1.e-12
        best=min(hist,key=lambda h:float(h['selection']))
        final,prev=hist[-1],hist[-2]
        falling=float(final['selection'])<float(prev['selection'])
        flag=int(best['step']=='20000' or falling)
        assert r['best']==best['step'] and int(r['budget_truncated'])==flag
        assert sha(A/f'orders/{s}.npz')==r['order_sha']
        with np.load(A/f'orders/{s}.npz',allow_pickle=False) as z:
            order=z['Hplus_index'];assert order.shape==(20000,16)
            assert np.array_equal(order,50*z['parent']+z['slot'])
            count=np.bincount(order.ravel()).reshape(130,50)[:,8:38]
            assert count.min()>0
        budgets.append(dict(seed=s,checks=len(hist),valid_each=612,best_step=best['step'],
            best_selection=best['selection'],selection_19900=prev['selection'],selection_20000=final['selection'],
            last_decreasing=int(falling),truncated=flag,dev_template_20000=final['template'],
            template_presentations=int(count.sum()),min_exposure=int(count.min()),max_exposure=int(count.max())))
    return arrays,budgets

def channel_metrics(blocks,ref):
    """Use the 03 score definitions. The template means alone do not determine R2."""
    out=[]
    refs={int(r['seed']):r for r in read(A/'performance.csv')
          if (r['arm'],r['mode'],r['scope'],r['group'])==('B11','fixed','ID','template')}
    refs['all']=ref
    for source in ('train','dev'):
        per_seed=[]
        for seed in seeds:
            group=[b for role,s,b in blocks if role==source and seed==s]
            values={k:np.concatenate([b[k] for b in group]) for k in group[0]}
            row=dict(source=source,seed=seed,keys=len(values['E']))
            assert row['keys']==(3900 if source=='train' else 540)
            for q in ('E',*channels):
                v=values[q]
                row[q]=float(v.mean())
                row[q+'_median']=float(np.median(v))
                row[q+'_P95']=float(np.quantile(v,.95))
                row[q+'_parent95']=float(np.quantile(v.reshape(-1,30).mean(axis=1),.95))
                if q!='E':
                    row[q+'_RMSE']=float(values[q+'_RMSE'].mean())
                    for mark in ('near','hit2','hit99','joint','undefined_R2'):
                        row[q+'_'+mark]=int(values[q+'_'+mark].sum())
            per_seed.append(row)
        # As in 03/checks03.py, average seed-specific quantiles. Sum counts.
        combined=dict(source=source,seed='all')
        for k,v in per_seed[0].items():
            if k in ('source','seed'):continue
            a=[r[k] for r in per_seed]
            combined[k]=sum(a) if isinstance(v,int) else float(np.mean(a))
        for row in per_seed+[combined]:
            if source=='dev':
                expected=refs[row['seed']]
                for k,v in row.items():
                    if k not in ('source','seed','keys'):
                        assert np.isclose(v,float(expected[k]),rtol=1e-11,atol=1e-13),(k,v,expected[k])
            out.append(row)
    return out

def audit(files,W):
    split=read(R/'scale_split.csv')
    assert [a['S_tag'] for a in split]==tags==e.tr and templates==e.templates==keys[8:38]
    assert all(old.records[r['S_tag']]['parent']==r['S_parent'] for r in split)
    assert len(e.sel)==18 and set(e.sel)=={t for t in old.dev if old.records[t]['role']=='select18'}
    assert len(set(old.records[t]['parent'] for t in tags+e.sel))==148
    assert Counter(old.records[t]['scale'] for t in e.sel)==dict(S1=6,S2=6,S3=6)
    train=index([a for a in read(A/'train_fixed.csv') if a['arm']=='B11'],'tag','seed')
    replay=index([a for a in read(R/'s_replay.csv') if a['cohort']=='ID' and a['group']=='template'],'tag','seed','key')
    assert len(train)==390 and len(replay)==1620
    records=[];max_diff=0.;blocks=[]
    for t in tags+e.sel:
        is_train=t in tags;r=old.records[t]
        if is_train:
            file=f'stats/{t}.npz'
            assert sha(A/file)==files[file]['sha256']
            data=e.load(file)
            assert [a['key'] for a in healthy if a['tag']==t and 8<=int(a['slot'])<38]==templates
            # Stored d is inverse max(norm^2,floor^2). This is enough to detect near-zero labels.
            d=np.column_stack([data[q+'d'][8:38] for q in 'UNT'])
            assert np.all(d>0) and np.isfinite(d).all()
            near=d>=(1/np.square(e.o.FLOOR))
        else:
            file=f'scores/{t}.csv'
            assert sha(A/file)==files[file]['sha256']
            dev=index([a for a in read(A/file) if a['arm']=='B11' and a['mode']=='fixed' and a['group']=='template'],'seed','key')
            assert len(dev)==90
        # Only C01-C30 from the two released views. Labels supply the denominators
        # and vector lengths for RMSE and R2, never features or checkpoint choices.
        y=(e.train if is_train else e.select).targets(t,templates)
        desc={}
        for j,q in enumerate(channels):
            v=y[q]
            raw=np.linalg.norm(v,axis=1)
            centered=np.linalg.norm(v-v.mean(axis=1)[:,None],axis=1)
            defined=(centered>0)&(np.ptp(v,axis=1)>0)
            desc[q]=(raw,centered,defined)
            if is_train:
                assert np.allclose(1/np.maximum(raw,e.o.FLOOR[j])**2,d[:,j],rtol=1e-11,atol=0)
        for s in seeds:
            if is_train:
                item=train.pop((t,str(s)))
                assert item['step']=='20000' and item['mode']=='fixed' and item['cohort']=='train'
                # Re-evaluate the 30 archived sufficient statistics only. No updates or refitting.
                errs=e.loss(W[s],data,np.arange(8,38),grad=False)
                diff=abs(float(errs.mean())-float(item['template']))
            else:
                rr=[dev[str(s),k] for k in templates]
                assert all(a['step']=='20000' and a['valid']=='1' and a['tag']==t and a['cohort']=='ID' for a in rr)
                errs=np.array([[float(a[q]) for q in channels] for a in rr])
                near=np.array([[float(a[q+'_norm'])<=f for q,f in zip(channels,e.o.FLOOR)] for a in rr])
                assert np.array_equal((~near)&(errs<=.02),np.array([[int(a[q+'_hit2']) for q in channels] for a in rr]))
                diff=max(abs(v-float(row['E'])) for v,row in zip(errs.mean(1),rr))
                for k,row in zip(templates,rr):
                    chk=replay.pop((t,str(s),k))
                    assert chk['valid']=='1' and chk['step']=='20000'
                    diff=max(diff,*[abs(float(row[q])-float(chk[q])) for q in (*channels,'E')])
            assert diff<1e-10 and errs.shape==(30,3) and np.isfinite(errs).all()
            max_diff=max(max_diff,diff)
            record=dict(source='train' if is_train else 'dev',tag=t,parent=r['parent'],family=r['family'],
                scale=r['scale'],seed=s,step=20000,valid=30,E=float(errs.mean()),replay_diff=diff)
            block={'E':errs.mean(1)}
            for j,q in enumerate(channels):
                raw,centered,defined=desc[q]
                assert np.array_equal(near[:,j],raw<=e.o.FLOOR[j])
                err=errs[:,j]
                abs_err=err*np.maximum(raw,e.o.FLOOR[j])
                r2=np.full(30,np.nan)
                r2[defined]=1-(abs_err[defined]/centered[defined])**2
                hits=(~near[:,j])&(err<=.02)
                block[q]=err
                block[q+'_RMSE']=abs_err/np.sqrt(y[q].shape[1])
                block[q+'_near']=near[:,j]
                block[q+'_hit2']=hits
                block[q+'_hit99']=r2>=.99
                block[q+'_joint']=hits&(r2>=.99)
                block[q+'_undefined_R2']=~defined
                record[q]=float(errs[:,j].mean())
                record[q+'_near']=int(near[:,j].sum())
                record[q+'_hit2']=int(((~near[:,j])&(errs[:,j]<=.02)).sum())
            records.append(record)
            blocks.append((record['source'],s,block))
    assert not train and not replay and len(records)==444
    return records,max_diff,blocks
def stats(rows):
    z={}
    for src in ('train','dev'):
        v=[a for a in rows if a['source']==src]
        z[src+'_parents']=len(set(a['parent'] for a in v))
        z[src+'_keys']=sum(a['valid'] for a in v)
        for q in ('E',*channels):
            z[src+'_'+q]=float(np.mean([a[q] for a in v]))
            if q!='E':
                for mark in ('_near','_hit2'):z[src+'_'+q+mark]=sum(a[q+mark] for a in v)
    for q in ('E',*channels):z[q+'_gap_pp']=100*(z['dev_'+q]-z['train_'+q])
    return z

def main():
    files=snapshot()
    models,budget=read_heads(files)
    rows,diff,blocks=audit(files,models)
    overall=stats(rows)
    assert (overall['train_keys'],overall['dev_keys'])==(11700,1620)
    seedrows=[dict(seed=s,**stats([a for a in rows if a['seed']==s])) for s in seeds]
    for r,h in zip(seedrows,budget):assert abs(r['dev_E']-float(h['dev_template_20000']))<1e-10
    ref=next(a for a in read(A/'summary.csv') if (a['arm'],a['mode'],a['scope'],a['group'])==('B11','fixed','ID','template'))
    assert int(ref['valid'])==1620 and not int(ref['new_fail'])
    for q in ('E',*channels):assert abs(float(ref[q])-overall['dev_'+q])<1e-10
    metrics=channel_metrics(blocks,ref)
    cells=[]
    for f in families:
        for scale in ['S1','S2','S3']:
            g=[r for r in rows if r['family']==f and r['scale']==scale]
            s=stats(g)
            assert s['train_parents'] in (14,15) and s['dev_parents']==2
            cells.append(dict(family=f,scale=scale,**s))
    # Two independent samples. Within each sample resample entire parents in each cell,
    # retaining all seeds and template loads. Never pair an unrelated train and dev parent.
    rng=np.random.default_rng(3104);boot={}
    for src in ['train','dev']:
        pieces=[]
        for cell in cells:
            part=[r for r in rows if r['source']==src and r['family']==cell['family'] and r['scale']==cell['scale']]
            val=np.array([np.mean([r['E'] for r in part if r['tag']==t]) for t in sorted(set(r['tag'] for r in part))])
            pieces.append(rng.choice(val,size=(2000,len(val))))
        boot[src]=np.hstack(pieces).mean(1)
    interval=np.quantile(100*(boot['dev']-boot['train']),[.025,.975])
    bounds=[r for r in read(A/'far_bounds.csv') if r['actual']=='1']
    assert len(index(bounds,'tag','key'))==150 and all(int(r['h'])==4 for r in bounds)
    assert not set(r['key'] for r in bounds)&set(templates)
    bound_n=sum(float(r['b12'])>.02 for r in bounds)
    assert bound_n==js(A/'bounds_gate.json')['A']
    result=dict(arm='B11',distribution='S',state='H',steps=20000,seeds=seeds,train_keys=11700,dev_keys=1620,
        missing=0,invalid=0,maximum_replay_difference=diff,template_gap_pp=overall['E_gap_pp'],
        equal_cell_gap_pp=float(np.mean([r['E_gap_pp'] for r in cells])),
        descriptive_interval_pp=interval.tolist(),resampling='independent train and dev, 2000 draws within family x scale, whole parents with all seeds, 3104, fixed weights',
        flagged=[r['seed'] for r in budget if r['truncated']],far_bounds_non_template=len(bounds),above_2pct_N=bound_n,
        B11_template_capacity_margin=None,nested_D=None,quantity_shortage_established=False,
        new_fits=0,new_parents=0,nested_65_130_run=False,expansion_260_run=False)
    for name,rs in [('parents',rows),('gap',seedrows+[dict(seed='mean',**overall)]),('cells',cells),('budget',budget),('channels',metrics)]:
        table(G/(name+'.csv'),rs)
    dump(G/'evidence.json',result)
    print(result)
if __name__=='__main__':main()
