"""Post-score execution checks. No model updates, no independent review signature."""
def controls(box):
    baseline=[v for v in rows(next(x for x in registry if x.name=='boundaries.csv')) if v['method']=='V' and v['reference']=='shared' and float(v['noise'])==1 and float(v['round_corr'])==.1 and int(v['cycles'])==10]
    assert {int(r['member']):int(r['groups'])for r in baseline}=={322:20,233:0,47:0,127:0}
    table('historical_control.csv',baseline)
    # Signed orientations have the same bounds. Both are included with their actual multiplicity.
    states=list(itertools.product(range(3),range(-5,6)))
    ix=np.array([6*d+abs(r) for d,r in states])
    pairs=[(i,j)for i,j in itertools.combinations(range(33),2) if mechanism(*states[i])!=mechanism(*states[j])]
    quartets=np.array([[states.index(k)for k in [(0,0),(d,0),(0,r),(d,r)]] for d,r in states if d*r])
    assert len(pairs)==292 and quartets.shape==(20,4)
    left,right=np.array(pairs).T;out=[]
    for scope in ['own','others_possible']:
        V=box['V'].copy()
        if scope=='own':V[:,0]=box['own_H']
        def separate(u,pad):
            a=u[:,ix[left]];b=u[:,ix[right]]
            return np.maximum(a[:,:,0]-b[:,:,1],b[:,:,0]-a[:,:,1])>2*pad[:,None]
        passed=separate(V,box['pad_V'])|separate(box['Y'],box['pad_Y'])
        good=np.ones((336,33),bool)
        for k,(i,j)in enumerate(pairs):
            good[:,i]&=passed[:,k];good[:,j]&=passed[:,k]
        groups=good[:,quartets].all(axis=2)
        for i in range(336):
            out.append(dict(member=i+1,scope=scope,pairs=292,passed_signed=int(passed[i].sum()),states=int(good[i].sum()),groups=int(groups[i].sum()),total_groups=20))
    table('local_controls.csv',out)
    return {name:dict(perfect=sum(v['groups']==20 for v in out if v['scope']==name),passes=sum(v['groups']for v in out if v['scope']==name))for name in ['own','others_possible']}

def rebuild(g,p):
    checked=[]
    B=g['B'];k=g['k']
    for member in [1,2,47,125,127,169,233,322,336]:
        i=member-1
        keep=np.arange(len(k))!=i
        A=(B[keep].T*k[keep])@B[keep]
        rest=1/(B[i]@np.linalg.solve(A,B[i]))
        for di,d in enumerate(ds):
            K=A+np.outer(B[i],B[i])*k[i]*(1-d)
            x=B[i]@np.linalg.solve(K,g['fc'])
            for ld,name in enumerate(cfg['loads']):
                z=(i,di,0,ld,1)
                checked.append(dict(member=member,d=d,load=name,rest_relative=abs(rest/g['rest'][i]-1),
                    abs_N=abs(x[ld]*k[i]*(1-d)-p['reaction_N'][z]),abs_mm=abs(x[ld]*1e3-p['dx_mm'][z])))
    table('reassembled.csv',checked)
    out={s:float(max(v[s] for v in checked))for s in ['rest_relative','abs_N','abs_mm']}
    assert out['abs_N']<1e-6 and out['abs_mm']<1e-9 and out['rest_relative']<1e-10
    return out

def tests(box):
    source('meter');source('node');source('infer')
    original=load('frames.npz')
    a=aggregate(original)
    b=aggregate(dict(raw=original['raw'][...,[1,0,3,2,4,5]],zero2=original['zero2'][...,[1,0,3,2,4]],line=-original['line']))
    gap=float(max(np.max(abs(a[k]-b[k]))for k in a))
    assert gap<1e-10
    c={k:v.copy()for k,v in original.items()}
    c['raw'][...,5]=np.nan
    altered=aggregate(c)
    assert all(np.array_equal(a[k],altered[k])for k in a if k not in ['qc','N'])
    assert not altered['qc'].any()
    v=dict(V_m=1.,V_x=1.,Y=1.)
    rejected=[use_request('V',1,q,box)[0]for q in [None,[],{},dict(v,N=1.),dict(v,Y=float('nan')),dict(v,Y=True),dict(v,Y='1'),dict(v,Y=float('inf'))]]
    assert rejected==['bad_packet']*4+['bad_input']*4
    assert propose(np.array([5,4,3,3,2]))==([0,1],[2,3]) and not propose(np.zeros(336))[0]
    x=box['supported'].copy();x[0]=False
    assert use_request('V',1,v,dict(box,supported=x))[0]=='not_issued'
    assert use_request('V',2,v,dict(box,supported=x))[0]=='not_issued'
    # Common frame cancels. An added identical zero offset changes neither contrast.
    c['raw'][:,:,0,:5]+=1.
    b=aggregate(c)
    assert all(np.allclose(a[k],b[k],atol=1e-10,rtol=0)for k in ['V_m','V_x','S','m8','x8'])
    # Exercise refusals even when the real sample contains no ties or conflicts.
    for flag,rods,measure,expected_alarm,expected_status in [
           (1,'1|2|3',[(j,'unaffected',[0],152)for j in (1,2,3)],1,'screen_exhausted'),
           (0,'1|2|3',[(j,'unaffected',[0],152)for j in (1,2,3)],0,'no_alarm'),
           (1,'',[],1,'unranked'),(0,'',[],0,'unranked'),
           (0,'1|2|3',[(j,'exclusive',[1],152)for j in (1,2)],1,'conflicting_rods')]:
        base=dict(id='0',layout='8',top=rods,leads='',alarm=flag,valid=1)
        r=decide(base,'guide_V',measure,None,None)
        assert (r['alarm'],r['status'])==(expected_alarm,expected_status)
        assert not r['top'] and not r['first'] and r['d']==r['r']==''
        assert (r['pred'],r['locref'])==(('H',0) if expected_status=='no_alarm' else ('R',1))
    return dict(mirror_gap=gap,F_removed=len(a['Y']),bad_packets=len(rejected),tie_tests=2,unavailable_tests=2,alarm_tests=5)

def main():
    for f in ('node_commit','request_commit','meter_commit','submission'):verify(f+'.json')
    g=load('graph.npz');p=load('profiles.npz');box=load('intervals.npz')
    h=readj('prepare.json')
    assert h['solves']==h['valid']==36288 and h['paths_ok']==8 and h['network_max_N']<1e-6
    t={v['id']:v for v in rows('truth.csv')}
    assert len(t)==1344 and Counter(r['mech']for r in t.values())==dict.fromkeys(('H','M','B','BM'),336)
    assert len({(r['d'],r['r'])for r in t.values() if r['mech']=='BM'})==20
    for r in t.values():
        if int(r['member']):
            assert int(r['reverse'])==int(float(r['C06'])*float(r['WX'])<0)
            assert int(r['weak'])==int(min(abs(float(r['C06'])),abs(float(r['WX'])))<1000.)
    node={(v['layout'],v['id']):v for v in rows('candidates.csv') if v['known']=='0'}
    req=rows('requests.csv')
    from_files={(v['layout'],v['id'],v['policy'],int(v['member']))for v in req}
    expected={(l,i,policy,j) for (l,i),r in node.items()for policy in ('fixed','guide')for j in unpack(r['fixed'if policy=='fixed'else 'top'])}
    assert len(req)==len(from_files) and expected==from_files
    keys={(v['id'],v['member'])for v in req}
    issued=rows('issued.csv');held=rows('heldback.csv')
    assert keys=={(v['id'],v['member'])for v in issued}=={(v['id'],v['member'])for v in held}
    assert len(keys)==len(issued)==len(held)
    for v in held:
        label=t[v['id']]['member']
        assert v['role']==('healthy'if label=='0'else 'self'if label==v['member']else 'other')
    out=dict(requests=len(req),distinct=len(keys),roles=Counter(v['role']for v in held),
        rebuilt=rebuild(g,p),known_controls=controls(box),tests=tests(box))
    sub={(v['layout'],v['id'],v['method']):v for v in rows('submitted.csv')}
    unchanged=0
    for (l,i,m),r in sub.items():
        if m=='guide_missing':
            assert all(r[q]==sub[l,i,'node'][q]for q in 'alarm top first pred d r d025 d975 r025 r975 status locref'.split())
            unchanged+=1
        if m.startswith('guide_'):assert set(unpack(r['top'])).issubset(unpack(node[l,i]['top']))
        assert int(r['reads'])<=456
    assert unchanged==2688
    # Check the actual local state against the support using truth after scoring only.
    outside=[];probes=rows('probes.csv')
    for v in probes:
        i=v['id'];r=t[i];j=v['member']
        assert (v['layout'],i,v['method'].split('_')[0],int(j))in expected
        if v['status']=='simulated_missing':continue
        truth=6*int(r['di'])+int(r['ri']) if r['member']==j else 0
        if truth not in unpack(v['support']):
            outside.append(dict(**v,true_key=truth))
    table('support_miss.csv',outside,['id','layout','method','member','status','reads','support','true_key'])
    out.update(fallback=unchanged,probes=len(probes),support_miss=len(outside),support_status=Counter(r['status']for r in outside))
    del probes
    agg=defaultdict(Counter)
    for v in rows('third.csv'):
        r=sub[v['layout'],v['id'],v['method']]
        if r['pred'] in ['R','H']:assert v['healthy_fallback']=='1'
        if v['result']!='failed':assert abs(float(v['total_error_mm'])-float(v['increment_error_mm']))<1e-10
        agg[v['layout'],v['method']][v['group']]+=1
    for r in rows('results.csv'):
        x=agg[r['layout'],r['method']]
        assert int(r['healthy'])==x['healthy'] and int(r['hit3'])==x['hit3'] and sum(x.values())==int(r['healthy'])+int(r['targets'])
        assert int(r['targets'])==(96 if r['method']=='known_node' else 1008)
    out.update(method_layouts=len(agg),scored=sum(sum(x.values())for x in agg.values()),failure_rows=sum(int(v['n']) for v in rows('failure_counts.csv')))
    with take(R/'failures.csv').open(encoding='utf8') as stream:
        reasons=Counter(r['reason']for r in csv.DictReader(stream))
    assert out['failure_rows']==sum(reasons.values()) and reasons['true_state_excluded']==len(outside)
    source('alarm_regression')
    out['alarm_revision']=compare_alarms(t,sub)
    dump('audit.json',out);print(out)
