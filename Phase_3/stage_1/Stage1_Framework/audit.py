"""Independent arithmetic checks over submitted predictions, cut lists, example and reader data."""
import zipfile

def key(v):return tuple(v[k] for k in ('condition','method','g','row'))
fields=['alarm','raw_top','top_hit','hit','refusal','failed','issued','recovered','extra']
def votes(v,cut):
    proposed=v['top'].split('|') if v['top'] else []
    amps=v['amplitudes'].split('|') if v['amplitudes'] else []
    assert len(set(proposed))==len(proposed)==len(amps)<=3
    assert all(0<=float(a)<=.800000001 for a in amps)
    assert not v['first'] or (int(v['group_n'])==1 and v['first']==proposed[0] and v['rate']==amps[0])
    labels={v[k]:float(v[d]) for k,d in [('member','d'),('member2','d2')] if v[k]}
    bad=v['failed']=='1'
    alarm=not bad and v['tol_ok']=='1' and float(v['score'])>cut
    refusal=not bad and (int(v['group_n'])==0 or (alarm and (int(v['group_n'])>3 or not proposed)))
    send=set(proposed) if alarm and not refusal else set()
    winner=v['first'] if send else ''
    given=bool(winner)
    success=given and set(labels)=={winner}
    l1=sum(labels.values())
    if given:
        truth=labels.get(winner,0.)
        l1+=abs(float(v['rate'])-truth)-truth
    return dict(alarm=int(alarm),raw_top=int(bool(labels) and set(labels)<=set(proposed)),
        top_hit=int(bool(labels) and set(labels)<=send),hit=int(success),refusal=int(refusal),failed=int(bad),
        issued=int(given),recovered=len(send.intersection(labels)),extra=len(send.difference(labels)),l1=l1,
        error=abs(float(v['rate'])-labels[winner]) if success else None)

def reconcile(folder,count,data,analytic):
    proposals={};observed=defaultdict(dict);agg=defaultdict(Counter);subsets=defaultdict(Counter)
    with (folder/'proposal.csv').open(encoding='utf8') as f:
        reader=csv.DictReader(f)
        submit_fields=tuple(reader.fieldnames)
        assert not {'member','d','scope','role','truth','D0','D1','S_half'}&set(submit_fields)
        for v in reader:proposals[key(v)]=tuple(v.values())
    assert len(proposals)==count
    cuts={(z['condition'],z['method'],z['fold']):z for z in rows(folder/'thresholds.csv')}
    assert len(cuts)==count//400
    with (folder/'cases.csv').open(encoding='utf8') as f:
        for v in csv.DictReader(f):
            k=key(v)
            c,m,g,r=k
            assert proposals.pop(k)==tuple(v[n] for n in submit_fields)
            assert v['fold']==split[g]['fold'] and v['n_candidates']==split[g]['members']
            h=v['scope']
            if h=='healthy':observed[c,m,v['fold']][g+'r'+r]=float(v['score'])
            level=float(cuts[c,m,v['fold']]['cut'])
            assert level==float(v['cut'])
            a=votes(v,level)
            assert all(int(v[j])==a[j] for j in fields),k
            assert abs(float(v['l1'])-a['l1'])<1.e-12
            assert (not v['error'] and a['error'] is None) or float(v['error'])==a['error']
            if k in analytic:
                chk=analytic.pop(k)
                adjusted=votes(v,float(chk['model_cut']))
                for j,j2 in [('alarm','model_alarm'),('top_hit','model_top'),('refusal','model_refusal'),('hit','model_first'),
                             ('recovered','recovered'),('extra','extra')]:
                    assert adjusted[j]==int(chk[j2])
            a.update(n=1,error=a['error'] or 0.,current_total=int(v['current']),reference_total=int(v['baseline']))
            agg[c,m,h].update(a)
            if h=='primary':
                for axis in ('role','d','scale'):
                    group=subsets[c,m,v[axis]]
                    group.update({j:a[j] for j in ('n','alarm','top_hit')})
    assert len(proposals)==0
    for (c,m,f),cut in cuts.items():
        k=str((int(f)+1)%3)
        z=observed[c,m,k]
        assert len(z)==120 and set(z)==set(cut['keys'].split('|')) and k==cut['cal_fold'] and cut['unused']==str((int(f)+2)%3)
        assert sorted(z.values())[114]==float(cut['cut'])
    results=rows(folder/'results.csv')
    assert len(agg)==len(results)==count//300
    for v in results:
        c,m,h=[v[j] for j in ['condition','method','scope']]
        z=agg[c,m,h]
        assert int(v['false_alarm'])==agg[c,m,'healthy']['alarm']
        for name in fields+['n','current_total','reference_total']:assert int(v[name])==z[name],(c,m,h,name)
        if v['amplitude_comparable']=='1':
            assert abs(z['l1']/z['n']-float(v['mean_l1']))<1.e-12
            if z['hit']:assert abs(z['error']/z['hit']-float(v['mae']))<1.e-12
        else:assert v['mae']==v['mean_l1']==''
        view=data['stats'][c+'_'+m]
        assert all(v[j]==a for j,a in view[h].items())
        if h=='primary':
            for name,vv in view['group'].items():assert vv==[subsets[c,m,name][j] for j in ('n','alarm','top_hit')]
    return dict(cases=count,thresholds=len(cuts),score_cells=len(results),groups=len(subsets))

def check_union():
    # Fresh normal-CDF bisection using direct exponentials. The lower endpoints
    # of roots on [-12,12] give conservative probability bounds, including clipping.
    names={'mixGain','mixGain2','zGain2'}
    cnt=0;checked=0;largest=0
    z={(v['g'],v['condition']):v for v in rows(Y/'diagnostic_cuts.csv')}
    for name in sorted({c for g,c in z}):
        j=0
        if name not in names:vec=np.load(R/('D0_'+name+'.npy'),allow_pickle=False)
        for g in graphs:
            with np.load(X/'templates'/(g+'.npz'),allow_pickle=False) as t:
                role=t['role'];cnts=Counter(role);m=len(role)
                weights=np.array([1/(3*cnts[q]) for q in role])
            if name in names:
                with np.load(X/'distances'/(g+'.npz'),allow_pickle=False) as f:d=f[name]
            else:d=vec[j:j+m]
            j+=m
            q=z[g,name]
            t=math.exp(float(q['Class2']))/3
            a,b=d.T
            lo=np.full(m,-12.);hi=-lo
            for _ in range(44):
                mid=(lo+hi)/2
                vals=(np.exp(a*(mid-.5*a))+np.exp(b*(mid-.5*b)))*weights/2
                lo=np.where(vals>t,lo,mid)
                hi=np.where(vals>t,mid,hi)
            assert min(lo)>-12.
            risk=.5*math.fsum(math.erfc(u/math.sqrt(2)) for u in lo)
            cont=m*math.erfc(math.sqrt(float(q['A0'])*.5))*.5
            assert max(risk,cont)<=.05,(g,name,risk,cont)
            largest=max(largest,risk,cont)
            cnt+=1;checked+=m
        assert j==53488
    assert cnt==270 and checked==481392
    return dict(conditions_graphs=cnt,rods=checked,max_bound=largest)

def release_evidence():
    timed=rows(R/'sessions.csv')
    jobs={v['job']:v['session_sha'] for v in timed}
    jobs.update({v:None for v in ['envelope_20261223_165351_719131','sensitivity_20261223_165434_425118','demo_20261223_165743_956805']})
    meta=[];out=io.BytesIO()
    names=['session.json','access.csv','verified.csv','timing.csv','cost.csv','preparation.csv','trace.json','observation.json']
    with zipfile.ZipFile(out,'w') as a:
        for k,v in jobs.items():
            d=R/'logs'/k
            h=sha(d/'session.json')
            if v:assert h==v
            s=json.loads((d/'session.json').read_bytes())
            assert sha(d/'access.csv')==s['access_sha256'] and s['ok'] and s['denied']==0
            assert all(t['num_threads']==1 for t in s['pools_start']+s['pools_end'])
            for name in names:
                if not (d/name).exists():continue
                a.writestr(zipfile.ZipInfo(k+'/'+name,date_time=(2026,12,23,0,0,0)),(d/name).read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
            meta.append(dict(job=k,seconds=s['seconds'],peak_MiB=s['peak_MiB'],access_count=len(rows(d/'access.csv')),
                             receipt=h,runner=s['code']['run.py']))
    table(R/'evidence_index.csv',meta)
    save(R/'evidence.zip',out.getvalue())
    return len(meta)

def verify_actions(data):
    probs={}
    for r in rows(V/'proposal.csv'):
        k=tuple(r[x] for x in ['condition','method','prior','g','row'])
        assert (float(r['model_mass'])>.5)==bool(r['rod'])==bool(r['median'])
        assert not r['median'] or (0<float(r['median'])<=.8 and r['rod']==r['winner'])
        assert k not in probs
        probs[k]=(r['rod'],r['median'])
    assert len(probs)==50400
    orig={}
    for folder in [R,X]:
        with (folder/'cases.csv').open(encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if (r['condition'],r['method'],'0.5',r['g'],r['row']) in probs:
                    orig[key(r)]={k:r[k] for k in ['scope','alarm','issued','first','top_hit','member','member2','d','d2']}
    assert len(orig)==25200
    summary=defaultdict(Counter)
    with (V/'cases.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            c,m,g,i=key(r)
            z=orig[c,m,g,i]
            p=r['prior']
            rod,d=probs.pop((c,m,p,g,i))
            emit=bool(rod and rod==z['first'] and z['issued']=='1')
            assert (d if emit else '')==r['rate']
            assert r['valid_top']==z['top_hit'] and r['alarm']==z['alarm'] and r['scope']==z['scope']
            target={a:float(z[b]) for a,b in ((z['member'],'d'),(z['member2'],'d2')) if a}
            delta={rod:float(d)} if emit else {}
            loss=sum(abs(target.get(a,0)-delta.get(a,0)) for a in set(delta)|set(target))
            assert abs(loss-float(r['loss']))<1.e-12
            hit=int(emit and rod in target)
            summary['_'.join([c,m,p,r['scope']])].update(n=1,published=int(emit),true_member=hit,wrong=int(emit)-hit,loss=loss)
    assert not probs and len(summary)==168
    for k,v in summary.items():
        view=data['severity'][k]
        assert all(int(view[z])==v[z] for z in ['n','published','true_member','wrong'])
        assert abs(v['loss']/v['n']-float(view['loss']))<1.e-10
    return dict(rows=50400,cells=len(summary))

def do_audit():
    page=(R/'report.html').read_text(encoding='utf8')
    data=json.loads(page.split('const db=',1)[1].split(';\nconst $=',1)[0])
    assert set(data['stats'])=={v['condition']+'_'+v['method'] for v in rows(R/'cost.csv')}
    assert len(data['examples'])==6 and len(data['align'])==42
    g=rows(Y/'decisions.csv');analytic={key(v):v for v in g}
    assert len(analytic)==len(g)==36000
    status={'analytic_decisions':len(g)}
    status['main']=reconcile(R,129600,data,analytic)
    status['axial']=reconcile(X,38400,data,analytic)
    assert len(analytic)==0
    status['model_only']=check_union()
    status['severity']=verify_actions(data)
    with zipfile.ZipFile(R/'demo.zip') as z:
        assert len(z.namelist())==6
        for name in z.namelist():
            assert len(Path(name).parts)==2 and Path(name).parts[0]=='demo'
            assert z.read(name)==(R/name).read_bytes()
    for p in [R/'failures.csv',X/'failures.csv',R/'replay_diff.csv',X/'difference.csv']:assert not rows(p)
    check=rows(R/'K4b_comparison.csv')
    assert len(check)==1200 and all(v['cut_archive']==v['cut_recalculated'] and v['alarm_archive']==v['alarm_A0']
        and v['refusal_archive']==v['refusal_A0'] and v['archive_top_hit']==v['A0_top_hit'] for v in check)
    status.update(K4b=len(check),archives=release_evidence(),embedded_cases_checked=len(data['examples']),
        demo_hash=sha(R/'demo.zip'),raw_receipts_hash=sha(R/'evidence.zip'),dashboard_hash=sha(R/'report.html'))
    dump(R/'audit.json',status)
    print(status)
