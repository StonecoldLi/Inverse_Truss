"""Only committed node records, registered nominal supports and the selected observation channels enter a decision."""
channels={'V':('V_m','V_x','Y'),'Y':('Y',),'G':('G',),'S':('S',),'F':('V_m','N','Y'),
          'fresh':('m7','x7','Y'),'V8':('m8','x8','Y'),'missing':()}
cost={'V':152,'Y':2,'G':6,'S':120,'F':152,'fresh':142,'V8':122,'missing':0}
def use_request(kind,j,data,boxes):
    if kind=='missing':return 'simulated_missing',[]
    if not isinstance(data,dict) or set(data)!=set(channels[kind]):return 'bad_packet',[]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in data.values()):return 'bad_input',[]
    i=j-1
    if not boxes['supported'][i] or (kind in ('V','V8','fresh') and not boxes['supported'].all()):return 'not_issued',[]
    if kind in ('V','fresh','V8'):
        q='m7' if kind=='fresh'else ('m8'if kind=='V8'else 'V_m')
        value=data[q]+boxes['coef'][i]*data[q.replace('m','x')]
        tests=[('V',kind,value),('Y','Y',data['Y'])]
    elif kind=='F':
        tests=[('F','F',data['V_m']-boxes['u'][i]*data['N']),('Y','Y',data['Y'])]
    else:tests=[(kind,kind,data[kind])]
    ok=np.ones(18,bool)
    for name,pad,v in tests:
        a=boxes[name][i];p=boxes['pad_'+pad][i]
        ok&=(a[:,0]-p<=v)&(v<=a[:,1]+p)
    support=np.flatnonzero(ok).tolist()
    if not support:return 'outside',[]
    if 0 in support:return ('unaffected' if len(support)==1 else 'overlap'),support
    return ('multiple_classes' if len(set(mechanism(m//6,m%6) for m in support))>1 else 'exclusive'),support

def interval(positions,weights):
    order=np.argsort(positions)
    v=positions[order];w=np.cumsum(weights[order])
    return float(v[np.searchsorted(w,.025)]),float(v[min(len(v)-1,np.searchsorted(w,.975))])

def decide(base,method,records,ll,indices):
    top=unpack(base['top']);i=int(base['id']);layout=int(base['layout'])
    alarm=bool(int(base['alarm']))
    locref=not int(base['valid']) or not top
    other=[];neg=[];localref=missing=reads=0;detail=''
    for j,status,support,n in records:
        reads+=n
        if status in ('exclusive','multiple_classes'):other.append((j,support))
        if status=='unaffected':neg.append(j)
        if status not in ('exclusive','unaffected'):localref+=1
        if status in ('bad_packet','bad_input','simulated_missing','not_issued'):missing+=1
    assert reads<=cfg['cap']
    leads=unpack(base['leads']);first=0;pred='H';dh=rh=dl=du=rl=ru=''
    avail=[j for j in top if j not in neg]
    allowed=None
    # A location refusal never rescinds an existing structural alarm.
    if locref:state='unranked'
    elif len(other)>1:state='conflicting_rods';locref=True;alarm=True
    elif other:
        first,allowed=other[0];avail=[first];alarm=True;state='local_positive'
    elif not alarm:state='no_alarm'
    elif not avail:state='screen_exhausted';locref=True
    else:
        state='node_retained'
        orig=dict(zip(top,map(float,base['scores'].split('|'))))
        wins=[j for j in avail if orig[avail[0]]-orig[j]<=cfg['tau']]
        first=avail[0] if len(wins)==1 else 0
    if alarm or locref:pred='R'
    if first:
        x=ll[first-1]
        keep=np.isin(indices,allowed) if allowed is not None else np.ones(len(x),dtype=bool)
        best=indices[keep & (x>=np.max(x[keep])-cfg['tau'])]
        types={mechanism(k//6,k%6)for k in (allowed if allowed is not None else best)}
        if len(types)==1:
            pred=types.pop()
            if len(best)==1:
                k=best[0];dh=ds[k//6];rh=rs[k%6]
                codes=indices[keep]
                wt=np.exp(x[keep]-np.max(x[keep]))/np.array([1 if len(indices)==3 else (5 if a<6 else 2 if a%6==0 else 10)for a in codes])
                wt=wt/wt.sum()
                dl,du=interval(ds[codes//6],wt);rl,ru=interval(rs[codes%6],wt)
    if method=='known_node':emit=base['top']
    else:emit=ids(avail) if alarm and not locref else ''
    return dict(id=i,method=method,layout=layout,alarm=int(alarm),top=emit,first=first,pred=pred,d=dh,r=rh,
        d025=dl,d975=du,r025=rl,r975=ru,status=state,reads=reads,locref=int(locref),localref=localref,
        missing=missing,p=base['p'] if method in ('node','known_node')else '',added=ids([j for j,_ in other]),excluded=ids(neg))

def main():
    verify('node_commit.json');verify('meter_commit.json')
    boxes=load('intervals.npz')
    pool={(int(v['id']),int(v['member'])):v for v in rows('issued.csv')}
    cand=rows('candidates.csv');node_data=load('candidates_detail.npz')
    timing=[];details=[];submitted=[];errors=[]
    assert use_request('V',1,list(channels['V']),boxes)[0]=='bad_packet'
    for base in cand:
        i=int(base['id']);layout=int(base['layout']);known=int(base['known'])
        key=('k' if known else 'u')+str(layout)
        ll=node_data['ll_'+key][i];ii=node_data['idx_'+key]
        methods=[('known_node','',[])] if known else [('node','',[])]+[(policy+'_'+kind,kind,unpack(base[points]))
            for policy,points in [('fixed','fixed'),('guide','top')] for kind in channels if kind!='missing' or policy=='guide']
        for method,ch,rods in methods:
            records=[];st=time.perf_counter_ns()
            for j in rods:
                try:
                    record=pool.get((i,j))
                    if record is None or record['qc']!='1' or (ch=='F' and record.get('force_zero')!='1'):status,support='not_issued',[]
                    else:status,support=use_request(ch,j,{k:float(record[k])for k in channels[ch]},boxes)
                except (KeyError,TypeError,ValueError,OverflowError,IndexError) as e:
                    status,support='bad_input',[]
                    errors.append(fail(i,'channel',status,repr(e),layout,method))
                n=0 if status=='not_issued' else cost[ch]
                records.append((j,status,support,n))
                details.append(dict(id=i,layout=layout,method=method,member=j,status=status,reads=n,support=ids(support)))
                if status not in ('unaffected','exclusive'):
                    errors.append(fail(i,'probe',status,'rod='+str(j)+';allowed='+ids(support),layout,method))
            try:q=decide(base,method,records,ll,ii)
            except (ValueError,TypeError,IndexError,ArithmeticError) as e:
                errors.append(fail(i,'final','invalid_local',repr(e),layout,method))
                q=decide(base,method,[],ll,ii);q.update(missing=len(rods),reads=sum(v[-1]for v in records))
            assert q['alarm']>=int(base['alarm']), (layout,method,i,'alarm lost')
            if q['status']=='screen_exhausted':
                assert q['alarm']==q['locref']==1 and q['pred']=='R' and not q['top'] and not q['first']
            timing.append(dict(id=i,method=method,layout=layout,ns=time.perf_counter_ns()-st))
            submitted.append(q)
    table(LOG/'performance.csv',timing)
    table('probes.csv',details);table('submitted.csv',submitted);table('infer_errors.csv',errors,failkeys)
    pin('submission.json',['node_commit.json','meter_commit.json','submitted.csv','probes.csv','infer.py'])
    print(len(submitted),len(details),len(errors),Counter(r['status'] for r in details))
