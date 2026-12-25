"""K4b retrospective comparison of issued fields, solely for the 1,200 archived development rows."""
def check(flag,name):
    if not flag:raise ValueError(name)
def decision(*,score,valid,failed,group,top,first,rate,cut,q,support):
    check(all(type(z) in (int,float) and math.isfinite(z) for z in (score,cut,q,support)),'numeric')
    check(0<=q<=1 and 0<=support<=1,'probability')
    check(type(group)==int and group>=0 and valid in (0,1) and failed in (0,1),'flags')
    check(type(top)==str and type(first)==str,'identifier')
    ids=top.split('|') if top else []
    check(len(ids)<=3 and len(set(ids))==len(ids) and all(k.isdigit() for k in ids),'members')
    if ids:check(1<=group<=len(ids),'group')
    check(not first or (ids and group==1 and ids[0]==first),'first')
    if first:check(rate!='' and math.isfinite(float(rate)) and 0<=float(rate)<=.8,'amplitude')
    else:check(rate=='','amplitude')
    above=score>cut
    alarm=bool(not failed and above and valid)
    structural=bool(not failed and (group==0 or (alarm and (group>3 or not ids))))
    low=alarm and q<support
    refusal=low or structural
    emit=alarm and not refusal
    issue=emit and group==1 and bool(first)
    return dict(above=int(above),alarm=int(alarm),structural=int(structural),low=int(low),refusal=int(refusal),
        emit=int(emit),issued=int(issue),final_top=top if emit else '',final_first=first if issue else '',estimate=rate if issue else '')
def tests():
    base=dict(score=5.,valid=1,failed=0,group=1,top='1|2|3',first='1',rate='0.12',cut=4.,q=.2,support=.1)
    cases=[
        ('above',{},'1011'),('equal',dict(score=4.),'0000'),('below',dict(score=3.),'0000'),
        ('next_float',dict(score=math.nextafter(4.,math.inf)),'1011'),
        ('q_equal',dict(q=.1),'1011'),('q_low',dict(q=math.nextafter(.1,0.)),'1100'),
        ('no_alarm_low',dict(score=4.,q=0.),'0000'),('invalid_gain',dict(valid=0),'0000'),
        ('solver_failure',dict(failed=1),'0000'),('two_tied',dict(group=2,first='',rate=''),'1010'),
        ('three_tied',dict(group=3,first='',rate=''),'1010'),('four_tied',dict(group=4,top='',first='',rate=''),'1100'),
        ('empty',dict(top='',first='',rate=''),'1100'),('zero_group',dict(group=0,top='',first='',rate='',score=0.),'0100'),
        ('bad_score',dict(score=math.nan),None),('bad_cut',dict(cut=math.inf),None),('bad_q',dict(q=1.01),None),
        ('bad_support',dict(support=-.1),None),('negative_size',dict(group=-1),None),('bad_flag',dict(failed=2),None),
        ('over_limit',dict(top='1|2|3|4'),None),('duplicate',dict(top='1|2|1'),None),
        ('wrong_first',dict(first='2'),None),('bad_d',dict(rate='.81'),None),('hidden_field',dict(truth='1'),None)]
    result=[]
    for name,diff,expect in cases:
        try:v=decision(**{**base,**diff})
        except (ValueError,TypeError) as e:
            assert expect is None,name
            result.append(dict(test=name,expected='reject',observed='reject',pass_test=1))
            continue
        state=''.join(str(v[k]) for k in ('alarm','refusal','emit','issued'))
        assert state==expect and bool(v['estimate'])==bool(v['issued']) and bool(v['final_top'])==bool(v['emit']),name
        result.append(dict(test=name,expected=expect,observed=state,pass_test=1))
    return result
def key(v):return v['g'],v['row']
def obs_evidence():
    loc=rows(R/'placement.csv')
    obs={}
    for g in graphs:
        P=int(split[g]['p'])
        places=[r['geo'] for r in loc if r['g']==g and int(r['rank'])<=P]
        with np.load(A/f'cache/{g}.npz',allow_pickle=False) as data:
            nodes=data['nodes'][:P].tolist()
            assert nodes==places and len(set(nodes))==P and P==int(data['p'])
            delta=data['delta'][:,:P,:]
            sd=np.tile(data['sigma'],(P,1))
            assert delta.shape==(40,P,2) and np.isfinite(delta).all() and np.all(sd>0)
            assert np.all(sd[0]==[float(split[g]['sigma_C06']),float(split[g]['sigma_WX'])])
            for i,r in enumerate(data['row']):
                packet=dict(units='mm',sd_definition='single read',nodes=nodes,loads=['C06','WX'],delta=delta[i].tolist(),
                    sd=sd.tolist(),valid=np.ones_like(sd,dtype=bool).tolist())
                digest=hashlib.sha256((json.dumps(packet,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
                assert (g,str(r)) not in obs
                obs[g,str(r)]=(digest,'|'.join(nodes))
    return obs
def do_records():
    assert (R/'split.csv').read_bytes()==(H/'split.csv').read_bytes()==(A/'split.csv').read_bytes()
    p=tests()
    props=[v for v in rows(R/'proposal.csv') if v['method']=='A0' and v['condition']=='geo10']
    archive=[v for v in rows(H/'oof.csv') if v['condition']=='geo10']
    assert len(props)==len(archive)==len(set(map(key,props)))==len(set(map(key,archive)))==1200
    old={key(v):v for v in archive}
    cuts={v['fold']:v for v in rows(H/'thresholds.csv') if v['condition']=='geo10'}
    main={v['fold']:v for v in rows(R/'thresholds.csv') if v['method']=='A0' and v['condition']=='geo10'}
    assert set(cuts)==set(main)=={'0','1','2'}
    for f,v in cuts.items():
        assert set([f,v['fit'],v['threshold']])==set(cuts)
        assert v['cut']==main[f]['cut'] and v['threshold']==main[f]['cal_fold'] and v['rank']=='115' and v['health_n']=='120'
    measured=obs_evidence()
    out=[];pairs=[]
    for v in props:
        k=key(v);a=old[k];g,row=k;model=split[g];f=model['fold'];t=cuts[f]
        assert all(a[k]==v[k] for k in ('score','group_n','top','first','failed','tol_ok','rate','amplitudes'))
        assert a['fold']==f and a['cut']==t['cut'] and a['q_cut']==t['q_cut']
        assert a['trigger']==a['actions']==a['extra_reads']=='0'
        assert a['candidates']==v['n_candidates']==model['members'] and v['points']==model['p']
        assert v['current']==v['baseline']==str(int(v['points'])*2)
        pd,q,qo,qi,qn=map(float,(a[k] for k in ('cal_d','cal_in','cal_out_given_d','cal_joint_in','cal_joint_out')))
        assert all(0<=i<=1 for i in (pd,q,qo,qi,qn)) and max(abs(pd*q-qi),abs(pd*qo-qn),abs(q+qo-1))<=1e-12
        result=decision(score=float(v['score']),valid=int(v['tol_ok']),failed=int(v['failed']),group=int(v['group_n']),
            top=v['top'],first=v['first'],rate=v['rate'],cut=float(t['cut']),q=q,support=float(t['q_cut']))
        assert all(a[name]==str(x) for name,x in result.items() if name!='estimate'),k
        digest,ids=measured[k]
        item=dict(g=g,row=row,development='K4b_geo10_A0',fit=t['fit'],health_fold=t['threshold'],evaluation_fold=f,
            graph=model['tag'],geometry=model['geometry_id'],input_sha256=digest,z_nodes=ids,loads='C06|W+X',
            sd_C06_mm=model['sigma_C06'],sd_WX_mm=model['sigma_WX'],current=v['current'],baseline=v['baseline'],
            extra_reads=a['extra_reads'],trigger=a['trigger'],actions=a['actions'],candidates=a['candidates'],
            score=v['score'],cut=t['cut'],failed=v['failed'])
        item.update({j:x for j,x in result.items() if j!='above'})
        item.update(lo_given_first=a['lo'] if result['issued'] else '',hi_given_first=a['hi'] if result['issued'] else '',
            physics_ms=a['ms'],probability_ms=a['prob_ms'])
        out.append(item)
        pairs.append(dict(g=g,row=row,fold=f,raw_top=v['top'],raw_first=v['first'],raw_d=v['rate'],group=v['group_n'],
            gain_ok=v['tol_ok'],above=result['above'],raw_damage=a['raw_d'],raw_in_given_damage=a['raw_in'],
            cal_damage=pd,cal_in_given_damage=q,cal_out_given_damage=qo,cal_joint_in=qi,cal_joint_out=qn,
            support=t['q_cut'],below_support=int(q<float(t['q_cut'])),low_after_alarm=result['low'],equal_archive=1))
    assert set(measured)==set(old)
    table(J/'decisions.csv',out);table(J/'comparison.csv',pairs);table(J/'boundary.csv',p)
    rec=dict(code=sha(J/'publish.py'),submitted=sha(R/'proposal.csv'),oof=sha(H/'oof.csv'),frozen=sha(H/'thresholds.csv'),
        outputs={n:sha(J/n) for n in ['decisions.csv','comparison.csv','boundary.csv']},count=len(out),boundary_tests=len(p),
        below_support=sum(t['below_support'] for t in pairs),low=sum(t['low_after_alarm'] for t in pairs),
        alarms=sum(t['alarm'] for t in out),issued=sum(t['issued'] for t in out))
    dump(J/'receipt.json',rec)
    print({k:x for k,x in rec.items() if isinstance(x,int)})
