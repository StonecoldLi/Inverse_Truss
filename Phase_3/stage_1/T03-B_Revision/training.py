"""K3a preflight for the compact physics-guided ranker, then strictly fit-only optimizer."""
from driver import *
from core import *
from fem import Model
from residual import initial,forward,logits,block_loss,step
import collections
def digest(w):return hashlib.sha256(w.tobytes()).hexdigest()
def training_source():return code('config.json plan.md run.py training.py core.py fem.py residual.py')
def training_data(g):
    assert int(g)<25
    x=graph(g);v=load_y(g,x,'fit_delta')
    with np.load(pin_a('targets/'+g+'.npz'),allow_pickle=False) as z:p=dict(z)
    assert set(p)==set('i ix d clean_ix clean_i clean_d'.split()) and np.array_equal(p['ix'],np.arange(80)) and np.array_equal(p['clean_ix'],[80])
    assert len(v['delta_mm'])==len(p['i'])==80 and sum(p['i']<0)==8 and np.all(v['sigma_mm']==x['sigma'])
    return x,v,p
def packed(x,y,sc):
    t,a=signal(x,sc);b=t@y;lu,lm=evidence(a,b,x['rho'])
    return feature(a,b,x['rho'],lu,lm),lm
def validate_labels():
    lab=list(read(pin_b('selection/labels.csv')))
    assert len(lab)==720
    labset=collections.defaultdict(list)
    for v in lab:
        g=v['g'];f=int(v['eval_fold'])
        assert int(g)>=25 and int(split[g]['fold'])==(f+2)%3
        labset[g].append((int(v['row']),int(v['i'])))
    assert len(labset)==30 and all(len(q)==24 and sum(i<0 for j,i in q)==12 and len(set(j for j,i in q))==24 for q in labset.values())
    return labset
def pre():
    assert not Path('training/pre.json').exists()
    assert all(len({r[k] for r in split.values()})==55 for k in ('parent','geometry_id','project_id'))
    raw=obj(pin_a('delta_pins.json'))['files']
    assert len(raw)==185 and all(sha(pin_a(k))==h for k,h in raw.items())
    reg={r['g']:r for r in read(pin_b('input_check/matched.csv'))}
    assert sum(int(v['matched']) for v in reg.values())==6211 and max(float(v['max_error_mm']) for v in reg.values())<1e-7
    assert len(validate_labels())==30
    ex=list(read(pin_a('exclude.csv')))
    assert len(ex)==75
    rows=[];checks=[];control=0
    for g in split:
        x=graph(g);m=len(x['rho']);v=load_y(g,x)
        assert len(v['valid'])==int(reg[g]['matched'])
        assert np.all(v['valid'])
        bad=0
        for kk in ('truth','reference_mm','row_id','D0','third'):
            try:strict({**v,kk:np.array([1])},x)
            except ValueError:bad+=1
        for key,alt in [('sigma_mm',v['sigma_mm']*0),('valid',~v['valid']),('delta_mm',v['delta_mm'][:,:-1])]:
            try:strict({**v,key:alt},x)
            except ValueError:bad+=1
        assert bad==8
        fe=Model({**x,'connectivity':x['connectivity'][:,::-1]},True)
        rows.append(dict(g=g,role=split[g]['role'],rows=len(v['valid']),members=m,p=len(x['pick']),rejections=bad,
                         template_err_mm=fe.terror,rho_err=fe.rerr,health_err_mm=np.max(abs(fe.base-x['base'])),
                         scale_err_mm=np.max(abs(fe.sigma-x['sigma']))))
        del fe
        if int(g)>=25:continue
        x,v,p=training_data(g)
        excluded={q['member'] for q in ex if q['tag']==split[g]['tag']}
        assert len(excluded)==3 and excluded.isdisjoint(set(x['member_ids'][p['i'][p['i']>=0]]))
        clean=load_y(g,x,'clean_delta')
        yz,sz=obs(clean,0);i=int(p['clean_i'][0]);d=float(p['clean_d'][0])
        t,a=signal(x,sz)
        top,n,ds,*_=ranked(t,yz,x['rho'])
        assert n==1 and top[0]==i and abs(ds[0]-d)<1e-6
        assert np.max(abs(t[i]*d/(1-d*x['rho'][i])-yz))<1e-6
        control+=1
        for seed in cfg['seeds']:
            rng=np.random.default_rng(234+seed+int(g))
            w=initial(seed);u=w.copy();u[64:]=rng.normal(0.,.1,8)
            y,sc=obs(v,int(np.flatnonzero(p['i']>=0)[0]));a0=packed(x,y,sc)
            assert np.array_equal(logits(w,a0),a0[1])
            # Synthetic logit impulse on a known physical row, independent of ordering.
            oracle=np.zeros(m);oracle[i]=1.e3
            assert groups(oracle,3)[0][0]==i
            e=0.
            for what in ('member','point','load','joint'):
                ip=rng.permutation(m) if what in ('member','joint') else np.arange(m)
                jp=rng.permutation(len(x['pick'])) if what in ('point','joint') else np.arange(len(x['pick']))
                lp=np.array([1,0]) if what in ('load','joint') else np.arange(2)
                tx={'T':x['T'][ip][:,jp][:,:,lp],'rho':x['rho'][ip]}
                f=packed(tx,y.reshape(-1,2)[jp][:,lp].ravel(),sc[lp])
                a1=logits(u,a0);err=np.max(abs(a1[ip]-logits(u,f))/(1+abs(a1[ip])))
                e=max(e,err)
                assert err<1e-8
            worst=0.
            for label in [-1,int(np.flatnonzero(p['i']>=0)[0])]:
                target=int(p['i'][label]) if label>=0 else -1
                for u0 in (w,u):
                    val,grad=forward(u0,a0,target,True)
                    assert np.all(np.isfinite(grad))
                    assert abs(block_loss(u0,(a0[0][None],a0[1][None],np.array([target])))-val)<1e-9
                    for z in range(3):
                        vec=rng.normal(size=w.size);vec/=np.linalg.norm(vec)
                        delta=vec*1e-5
                        fd=(forward(u0+delta,a0,target)-forward(u0-delta,a0,target))/2e-5
                        worst=max(worst,abs(fd-grad@vec))
            assert worst<1e-6
            checks.append(dict(g=g,seed=seed,initial=digest(w),oracle_id=x['member_ids'][i],positive=1,transforms=4,
                               relative_max=e,gradient_tests=12,max_abs_fd=worst,excluded=len(excluded),fit_n=len(p['ix'])))
    assert control==25 and len(checks)==75 and len(rows)==55
    put('split.csv',pin_b('split.csv').read_bytes())
    table('training/graph_check.csv',rows);table('training/gradient_check.csv',checks)
    out=dict(sources=training_source(),input_sha=sha(A/'delta_pins.json'),nfiles=len(raw),input_pins=raw,
             readout=code('training/graph_check.csv training/gradient_check.csv split.csv'),
             verified_original=sha(B/'input_check/matched.csv'),gradient_n=sum(r['gradient_tests'] for r in checks),
             transform_n=sum(r['transforms'] for r in checks),noiseless=control,rejected=sum(r['rejections'] for r in rows),
             calibrated_folds=[(f,(f+1)%3,(f+2)%3) for f in range(3)],
             initial={seed:digest(initial(seed)) for seed in cfg['seeds']},env=envthreads(),timestamp=now(),python=sys.version)
    dump('training/pre.json',out)
    return {k:out[k] for k in ['nfiles','gradient_n','transform_n','noiseless','rejected']}
def fit(seed):
    assert seed in cfg['seeds']
    out=Path('training')/str(seed)
    assert not out.exists()
    record=obj('training/pre.json')
    validate(record['sources']);validate(record['readout'])
    assert record['sources']==training_source() and record['python']==sys.version and record['env']==envthreads()
    assert sha(pin_a('delta_pins.json'))==record['input_sha']
    assert all(sha(pin_a(k))==h for k,h in record['input_pins'].items())
    begin=clock()
    xs={};pos={};neg={};ys={};validation={};lab=validate_labels()
    for g in split:
        if int(g)<25:
            x,v,p=training_data(g)
            xs[g]=[packed(x,*obs(v,j)) for j in p['ix']]
            ys[g]=p['i']
            pos[g]=np.flatnonzero(ys[g]>=0);neg[g]=np.flatnonzero(ys[g]<0)
        else:
            x=graph(g);v=load_y(g,x);f=(int(split[g]['fold'])+1)%3
            assert all(np.array_equal(v['sigma_mm'][j],x['sigma']) for j,i in lab[g])
            z=[packed(x,*obs(v,j)) for j,i in lab[g]]
            validation[g]=(np.stack([a[0] for a in z]),np.stack([a[1] for a in z]),np.array([i for j,i in lab[g]]))
    select={f:[g for g in validation if int(split[g]['fold'])==(f+2)%3] for f in range(3)}
    assert len(xs)==25 and all(len(v)==10 for v in select.values())
    h=cfg['model'];best=np.full(3,np.inf);wait=np.zeros(3,int)
    w=initial(seed);first=np.zeros_like(w);second=first.copy()
    assert digest(w)==record['initial'][str(seed)]
    info=dict(seed=seed,pre=sha('training/pre.json'),selection=sha(B/'selection/labels.csv'),initial=digest(w),
              valid=select,train_g=list(xs),steps=h,timestamp=now(),cache_ms=duration(begin),source=training_source())
    dump(out/'start.json',info)
    rng=np.random.default_rng(seed)
    trace=[];curve=[];models={};weights=[];start=clock()
    for i in range(1,h['steps']+1):
        if (i-1)%25==0:perm=rng.permutation(list(xs))
        g=perm[(i-1)%25]
        idx=np.r_[rng.choice(pos[g],h['batch'][0],replace=False),rng.choice(neg[g],h['batch'][1],replace=False)]
        tic=clock();fval=[];G=[]
        for j in idx:
            val,grad=forward(w,xs[g][j],ys[g][j],True);fval.append(val);G.append(grad)
        norm=step(w,np.mean(G,axis=0),first,second,i,h['lr'],h['ridge'],h['grad_cap'])
        ms=duration(tic)
        assert np.isfinite(w).all() and all(j<80 for j in idx)
        trace.append(dict(step=i,g=g,indices=sexp(idx),loss=np.mean(fval),grad_norm=norm,update_ms=ms))
        if i%h['period']:continue
        for f in range(3):
            if wait[f]>=h['patience']:continue
            tic=clock()
            loss=float(np.mean([block_loss(w,validation[fg]) for fg in select[f]]))
            improved=loss<best[f]-h['min_gain']
            if improved:
                best[f]=loss;wait[f]=0
                models[f]=dict(step=i,loss=loss,weight=w.tolist(),sha=digest(w))
            else:wait[f]+=1
            curve.append(dict(seed=seed,step=i,eval_fold=f,select_g=sexp(select[f]),loss=loss,improved=int(improved),
                              best=best[f],wait=wait[f],selected_step=models[f]['step'],ms=duration(tic)))
        weights.append(dict(step=i,weight=w.tolist(),sha=digest(w)))
        if np.all(wait>=h['patience']):break
    table(out/'trace.csv',trace);table(out/'selection.csv',curve)
    dump(out/'weights.json',weights)
    info=dict(seed=seed,start=sha(out/'start.json'),models=models,steps=i,draws=i*4,seconds=clock()-start,
              finished=now(),weights=sha(out/'weights.json'),trace=sha(out/'trace.csv'),selection=sha(out/'selection.csv'))
    dump(out/'done.json',info)
    print(seed,i,best,flush=True)
    return dict(steps=i,seed=seed,selected=[m['step'] for m in models.values()],receipt=sha(out/'done.json'))
def main():return pre() if job=='pre' else fit(int(args[0]))
