"""Execution-side checks only. This script never rewrites a prediction."""
def inputs_review():
    docs=[O/k for k in ('plan.md','revision.md','K5b_supplement/README.md','exploration/geometry/README.md',
        'exploration/mixture/README.md','prepare.py','node.py','beam5.py','issue.py','meter.py','bounds.py',
        'infer.py','score_method.md','run.py','config.json')]
    docs+=[O.parent/'T05b_Review/review.md',O.parent/'T05b_Review_KR/decision.md',
        ROOT/'Phase_3/stage_1/astra_phase3_stage1_todo_v1.0_20261221.md',ROOT/'Phase_2/Phase_2收尾与T00实测工程资料盘点报告_20261221.md',
        W.parents[1]/'S2-01/work/interface.md',todo]
    # Historical manifest itself is read only to verify explicitly selected entries.
    m=O/'manifest.csv'
    catalog={r['path']:r for r in parse(read(m,'48f1e9c44994c9aab140e33e2e58850896053e7559411b932c237e341195c045'))}
    data=[]
    for p in [m]+docs+[O/k for k in PINS]:
        b=read(p);h=sha(b)
        if p.parent==O and p!=m:assert catalog[p.name]['sha256']==h
        data.append(dict(path=rel(p),use=('nominal' if p.name in PINS else 'tracker_before' if p==todo else 'protocol_or_source'),size=len(b),sha256=h))
    table('sources.csv',data)
def verify_logs():
    timings=[]
    for step,d in sorted(cache.items(),key=lambda v:v[1]['start']):
        log=get('logs/'+step+'.csv');assert sha(log)==d['access_sha']
        for a in parse(log):
            path=a['path']
            assert a['allowed']=='1'
            if a['action']=='w':assert (ROOT/path).is_relative_to(W)
            if step in ('screening','answer','opred'):
                assert '/private/' not in path and not path.endswith(('scored.csv','screen.csv','failures.csv'))
        for k,h in d['outputs'].items():assert sha(get(k))==h
        assert d['seconds']<1800 and d['peak_mib']<4096 and d['ok']
        for pool in (d['before'],d['after']):assert pool and all(q['num_threads']==1 for q in pool)
        work=None
        if step in ('screening','opred','answer'):
            work=obj(step+'_worker.json')
            assert work['packets']==(6720 if step=='answer' else 8064)
            assert all(q['num_threads']==1 for q in work['before']+work['after'])
        timings.append(dict(step=step,start=d['start'],end=d['end'],seconds=d['seconds'],parent_peak_mib=d['peak_mib'],
            worker_peak_mib=work['peak_mib'] if work else '',packets=work['packets'] if work else '',threads=1))
    for f,s in [('frozen.json','synth'),('screen_commit.json','grantG'),('G_commit.json','grantV'),
                ('V_commit.json','answer'),('submission.json','score')]:
        assert obj(f)['at']<cache[s]['start']
    table('resources.csv',timings)
def verify_data():
    g=unpack(hist('graph.npz'));a=unpack(hist('profiles.npz'))
    truth=rows('private/truth.csv');f=load('frames.npz')['frames']
    m=load('nominal.npz');vis=rows('visibility.csv')
    assert len(vis)==294 and len(rows('optical_mask.csv'))==336
    assert [int(x['id']) for x in truth]==list(range(1344))
    assert Counter(x['mech'] for x in truth)==dict(H=336,M=336,B=336,BM=336)
    for j in range(1,337):
        q={r['mech']:r for r in truth if int(r['group'])==j}
        assert q['H']['member']=='0' and q['B']['theta']==q['BM']['theta'] and q['B']['r']==q['BM']['r'] and q['M']['d']==q['BM']['d']
    # Reconstruct the clean signal in physical units and check the common instrument errors.
    ii=m['X72'];gen=rng(5);frame_error=0.
    for i,t in enumerate(truth):
        base=gen.standard_normal((2,2,260))*g['sigma'][None,:,None]+1000*g['u'].T
        if int(t['member']):
            j=int(t['member'])-1
            alt=a['dx_mm'][j,int(t['di']),int(t['ri']),:,1]
            base[1]+=np.outer(alt-g['x'][j],g['T'][:,j])
        frame_error=max(frame_error,float(np.max(abs((base-f[i])[:,:,ii]))))
    assert frame_error<1e-12
    cases={(q['layout'],int(q['id'])):q for q in rows('shortlist.csv')}
    ids=lambda s:[int(j) for j in s.split('|') if j]
    assert len(cases)==8064
    cuts={r['layout']:float(r['cut']) for r in rows('cuts.csv')}
    cal=load('calibration.npz');worst=0.;ranks={}
    # Alternative calculation: take the two channel projections first, then multiply by the 17 pairs of extensions.
    for k,cut in cuts.items():
        assert len(cal[k])==9999 and sorted(cal[k])[9499]==cut
        mask=m[k];T=g['T'][mask];scale=2*g['sigma']**2
        assert set(mask)=={int(r['free_row']) for r in vis if r[k]=='1'}
        assert len(mask)==len(set(mask))==(216 if k=='X72' else 72)
        delta=a['dx_mm'][...,1].reshape(336,18,2)[:,1:]-g['x'][:,None,:]
        sq=(T*T).sum(0)[:,None]*np.sum(delta*delta/scale,axis=2)/2
        y=(f[:,1]-f[:,0])[:,:,mask]
        q=(y@T)/scale[None,:,None]
        for i,u in enumerate(q):
            L=u[0,:,None]*delta[:,:,0]+u[1,:,None]*delta[:,:,1]-sq
            s=L.max(1);top=[];avail=np.ones(336,bool)
            while len(top)<3:
                t=np.where(avail & (s>=s[avail].max()-1e-9))[0]
                if len(t)+len(top)>3:break
                top.extend((t[np.argsort(-s[t],kind='stable')]+1).tolist());avail[t]=False
            v=cases[k,i];assert top==ids(v['pre']) and int(s.max()>cut)==int(v['initial'])
            worst=max(worst,abs(s.max()-float(v['best'])))
            j=int(truth[i]['member'])-1
            if j>=0:ranks[k,i]=int(1+sum(s>s[j]+1e-9))
        budget()
    assert worst<1e-8
    # Recover each registered local request and its permitted scalar count.
    gv={}
    for name in ['G','V']:
        z=load(name+'.npz')
        given={tuple(v) for v in z['keys']}
        want={(int(r['id']),int(r['member'])) for r in rows('requests.csv') if r[name]=='1'}
        assert given==want and len(given)==len(z['values'])
        gv[name]=dict(zip(map(tuple,z['keys']),z['values']))
    box=unpack(hist('intervals.npz'))
    submissions=rows('submitted.csv')
    tested=0
    for r in submissions:
        key=r['layout'];i=int(r['id']);v=cases[key,i];pre=ids(r['pre'])
        assert pre==ids(v['pre']) and int(r['initial'])==int(v['initial'])<=int(r['alarm'])
        assert set(ids(r['top']))<=set(pre) and len(ids(r['top']))<=3
        if r['method']=='node':
            assert int(r['reads'])==(864 if key=='X72' else 288)
            continue
        fine=int(r['fine']);assert fine==int(v['fine'])==pre[0]
        assert int(r['reads'])==288+len(pre)*6+150<=488
        for j,p in zip(pre,r['probes'].split('|')):
            ii=j-1;line=gv['G'][i,j]
            if j==fine:
                mat=gv['V'][i,j];c=mat[:,2]-mat[:,1]
                val=np.mean(c[:,:4])+box['coef'][ii]*np.mean(c[:,4])
                obs=[('V',val),('Y',np.linalg.norm(line[1]))]
            else:
                obs=[('G',np.linalg.norm(np.array([.5**.5,1.,.5**.5])@line/2))]
            held=np.ones(18,bool)
            for code,x in obs:
                band=box[code][ii];pad=box['pad_'+code][ii]
                held&=(band[:,0]-x<=pad)&(x-band[:,1]<=pad)
            h,status,vals=p.split(':')
            assert int(h)==j and np.flatnonzero(held).tolist()==[int(n) for n in vals.split(',') if n]
            tested+=1
    assert tested==20160
    return dict(delta_frames_mm=frame_error,best_abs_error=worst,screen_rows=len(cases),probes=tested),ranks
def checks(ranks):
    v=rows('scored.csv');assert len(v)==14784
    scores={(q['layout'],q['method'],int(q['id'])):q for q in v};assert len(scores)==len(v)
    sets=defaultdict(list);joint=Counter()
    for q in v:
        l,k,i=q['layout'],q['method'],int(q['id'])
        target=q['mech']!='H'
        assert not int(q['failed']) and not int(q['absent'])
        hit=target and q['alarm']=='1' and q['member'] in q['top'].split('|') and q['locref']=='0'
        assert int(hit)==int(q['hit3']) and int(hit and q['pred']==q['mech'])==int(q['joint3'])
        for scope in [q['mech'],'all']+(['targets'] if target else [])+(['bent'] if q['mech'] in ('B','BM') else []):
            sets[l,k,scope].append(q)
        joint[l,k,q['mech'],q['pred']]+=1
    for q in rows('screen.csv'):
        arr=sets[q['layout'],q['method'],q['scope']]
        assert len(arr)==int(q['n'])
        for col in 'alarm prehit hit3 hit1 joint3 joint1 missed_screen locref mechref failed'.split():
            assert sum(int(r[col]) for r in arr)==int(q[col])
    for q in rows('mechanisms.csv'):
        for pred in ['H','M','B','BM','R']:
            assert int(q[pred])==joint[q['layout'],q['method'],q['mech'],pred]
    for r in rows('paired.csv'):
        u=sets[r['layout'],r['method'],r['scope']]
        a={int(t['id']) for t in u if t[r['event']]=='1'}
        b={int(t['id']) for t in sets[r['base_layout'],r['base_method'],r['scope']] if t[r['event']]=='1'}
        assert (len(a-b),len(b-a),len(a)-len(b))==tuple(int(r[t]) for t in ['gained','lost','net'])
    summary=[]
    for i in range(1344):
        z=scores['Z72','local',i];x=scores['D24','local',i]
        if z['mech']=='H':continue
        line={k:z[k] for k in 'id member mech true_d true_r kind weak reverse'.split()}
        for prefix,t in [('Z72',z),('D24',x)]:
            line[prefix+'_rank']=ranks[prefix,i]
            for k in 'pre prehit initial fine alarm top first pred hit3 joint3 mechref wrong_first'.split():line[prefix+'_'+k]=t[k]
        for k in 'prehit hit3 joint3 wrong_first'.split():line['change_'+k]=int(x[k])-int(z[k])
        summary.append(line)
    table('transitions.csv',summary)
    # Availability accounting only. No predictions are combined across arms.
    coverage=defaultdict(Counter)
    for q in rows('optical_cases.csv'):
        if q['state'] not in ('B','BM'):continue
        for layout in ['Z72','D24']:
            u=scores[layout,'node',int(q['id'])]
            if u['prehit']=='1':continue
            for label in [q['state'],'bent']:
                key=layout,q['method'],q['visible_n'],label
                z=coverage[key];z['missed']+=1;z['visible']+=int(q['target_visible']);z['hit']+=int(q['top3'])
    table('optical_reach.csv',[dict(layout=l,method=m,n_visible=n,scope=k,missed_pre=z['missed'],
          in_mask=z['visible'],optical_hit=z['hit'],hidden=z['missed']-z['visible']) for (l,m,n,k),z in coverage.items()])
def main():
    inputs_review();verify_logs()
    result,ranks=verify_data();checks(ranks)
    dump('verification.json',dict(status='execution_checks_only',**result,scored=14784,paired=2220,
        nominal_only=True,commit_order=True,alarm_revocations=0,screen_mismatches=0,missing_predictions=0))
