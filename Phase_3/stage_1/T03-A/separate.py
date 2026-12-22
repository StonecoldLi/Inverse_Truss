"""Isolate raw paired archives, retaining all original pin keys and row order."""
from common import *
from collections import Counter
import numpy as np
from observations import check, fitting, inference, FIELDS, standard

def source(k):
    return 'private/raw/'+k if k.split('/')[0] in ('fit','visible') else k

def migrate(pins):
    # Only move the two explicitly named, hash-verified input folders within this task.
    dest=D/'private'/'raw'
    need(dest.resolve()==dest and dest.is_relative_to(D),'destination')
    dest.mkdir(exist_ok=True)
    for folder in ('fit','visible'):
        old=D/folder;new=dest/folder
        need(old.resolve()==old and new.resolve()==new and old.parent==D and new.parent==dest,'scope')
        if not old.exists():continue
        names={Path(k).name:h for k,h in pins.items() if k.startswith(folder+'/')}
        need(not new.exists() and set(p.name for p in old.iterdir())==set(names),'input inventory')
        for f,h in names.items():need((old/f).resolve()==old/f and hashfile(old/f)==h,f)
        old.rename(new)

def separate():
    pins=obj('pins.json')
    if (D/'fit').exists() or (D/'visible').exists():
        previous=obj('revision/prior.json')
        need(hashfile(previous['archive'])==previous['sha256'] and previous['files']['pins.json']==hashfile('pins.json'),'backup')
        migrate(pins)
    for k,h in pins.items():need(hashfile(source(k))==h,k)
    files={k:h for k,h in pins.items() if k.startswith('registry/')}
    def commit(k,values):
        if (D/k).exists():
            old=load(k)
            need(set(old)==set(values) and all(old[t].dtype==v.dtype and old[t].shape==v.shape and
                 old[t].tobytes()==v.tobytes() for t,v in values.items()),k)
        else:save(k,**values)
        files[k]=hashfile(k)
    stats=[];rejections=[]
    for g in ids():
        x=load('registry/'+g+'.npz')
        p=len(x['pick'])
        def convert(raw):
            need(set(raw)=={'baseline','current','sigma','base_valid','current_valid'},'raw keys')
            for k in ('current','baseline'):
                v=raw[k];need(v.dtype==np.float64 and v.shape==(len(v),p,2) and np.isfinite(v).all(),k)
            for k in ('current_valid','base_valid'):
                v=raw[k];need(v.dtype==bool and v.shape==raw['current'].shape and v.all(),k)
            a=check(dict(delta_mm=raw['current']-raw['baseline'],sigma_mm=raw['sigma'],
                valid=raw['current_valid']&raw['base_valid']),p,x['sigma'])
            return a
        v=load(source('visible/'+g+'.npz'));y=convert(v)
        commit('replay/'+g+'.npz',y)
        ref=inference(g,x)
        need(np.array_equal(standard(ref),(v['current']-v['baseline'])/(np.sqrt(2)*v['sigma'][:,None,:])),g)
        for field in ('baseline','current','base','i','baseline_id','D0','delta_mm','valid','sigma_mm'):
            q={k:a.copy() for k,a in y.items()}
            if field not in q:q[field]=np.zeros(1)
            elif field=='valid':q[field][0,0,0]=False
            elif field=='sigma_mm':q[field][0,0]=.003
            else:q[field][0,0,0]=np.nan
            try:check(q,p,x['sigma'])
            except ValueError:rejections.append(dict(g=g,test=field,rejected=1))
            else:raise ValueError(field)
        row=dict(g=g,replay_rows=len(y['valid']),fit=0,clean=0,raw_count_probe_correct=0,
                 raw_unique_baselines=0,unique_fit_delta=0,fit_health=0,fit_damage=0)
        if g in ids(25):
            f=load(source('fit/'+g+'.npz'))
            t={k:f.pop(k) for k in ('ix','i','d','clean_ix','clean_i','clean_d')}
            s=convert(f)
            commit('targets/'+g+'.npz',t)
            for head,ix in [('fit_delta',t['ix']),('clean_delta',t['clean_ix'])]:
                commit(head+'/'+g+'.npz',{k:a[ix] for k,a in s.items()})
            actual,labels=fitting(g,x)
            need(all(actual[k].tobytes()==s[k].tobytes() for k in FIELDS) and
                 all(np.array_equal(labels[k],v) for k,v in t.items()),g)
            b=[r.tobytes() for r in f['baseline'][:80]];freq=Counter(b)
            probe=sum((freq[h]>1)==(i>=0) for h,i in zip(b,t['i']))
            distinct=len({r.tobytes() for r in actual['delta_mm'][:80]})
            need(distinct==80 and probe==80,(g,probe,distinct))
            row.update(fit=80,clean=1,raw_count_probe_correct=probe,raw_unique_baselines=len(freq),
                       unique_fit_delta=distinct,fit_health=int(sum(t['i']<0)),fit_damage=int(sum(t['i']>=0)))
        stats.append(row)
    need(len(files)==185 and len(rejections)==495,'input tests')
    table('revision/inputs.csv',stats);table('revision/rejected.csv',rejections)
    dump('delta_pins.json',dict(raw_pin=hashfile('pins.json'),files=files))
    return dict(files=len(files),rejected=len(rejections),fit=2000,controls=25,replay=sum(r['replay_rows'] for r in stats))
