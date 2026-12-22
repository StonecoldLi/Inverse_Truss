"""Recover the sole proposed input, and reconcile KR lines to frozen rows and cases."""
def document():
    c=get(T/'results.csv')
    adj=get(T/'stat/adjacent.csv').query("scope=='primary'").set_index(['left','method'])
    s=get(T/'action/run01/summary.csv')
    ti=get(T/'action/run01/intervals.csv').set_index(['arm','scope','cohort','metric'])
    ap=get(T/'action/run01/paired.csv').query("scope=='primary' and cohort=='all' and b=='base' and metric=='top_hit'").set_index('a')
    u=get(V/'tables/transfer.csv')
    records=[]
    def count(s,keys):return [s[k] for k in keys.split()]
    def check(line,actual,expected):
        nums=[float(a) for a in re.findall(r'-?\d+(?:\.\d+)?',actual.replace('–',' ').replace('−','-'))]
        assert len(nums)==len(expected),(line,actual,expected)
        err=np.max(np.abs(np.array(nums)-np.array(expected,float)),initial=0.)
        assert err<=.0050000001,(line,nums,expected)
        return len(nums),err
    group=''
    for j,line in enumerate((K/'conditions.md').read_text(encoding='utf8').splitlines(),1):
        if line.startswith('## '):
            method=line.split()[1];group='main' if method in ('A0','Simple','P10') else 'all' if '一次补测' in line else 'transfer'
        if line.startswith('### 仅触发'):group='trigger'
        if not re.match(r'^\|[\w]+ · \d+\|',line):continue
        head,*z=line.strip('|').split('|');label,n=head.split(' · ');pos=int(n)-2;extra=[]
        if group=='main':
            t=c.iloc[pos];assert (t.condition,t.method,t.scope)==(label,method,'primary')
            points=[t.points_min] if t.points_min==t.points_max else [t.points_min,t.points_max]
            if len(z)==6 and z[5]!='—':
                v=adj.loc[(label,method)]
                extra=count(v,'gain loss top_hit_pp top_hit_pp_lo top_hit_pp_hi')
            vals=points+count(t,'raw_top above tol_ok alarm')+[t.top_hit]+[100*x for x in count(t,'top_hit_rate top_hit_rate_lo top_hit_rate_hi')]+[t.false_alarm]+[100*x for x in count(t,'false_rate false_rate_lo false_rate_hi')]+count(t,'hit wrong refusal')+extra
        elif group=='transfer':
            t=u.iloc[pos];assert (t.condition,t.threshold,t.treatment,t.scope)==(label,z[0],'A0','primary')
            vals=[t.top_hit]+[100*x for x in count(t,'top_rate top_lo top_hi')]+[t.fp]+[100*x for x in count(t,'fp_rate fp_lo fp_hi')]+count(t,'alarm wrong')
        else:
            t=s.iloc[pos];assert (t.arm,t.scope,t.cohort)==(label,'primary',group)
            h=s[(s.arm==label)&(s.scope=='healthy')&(s.cohort==group)].iloc[0]
            if group=='all' and label!='base':extra=count(ap.loc[label],'positive negative delta lo hi')
            vals=count(t,'raw_top alarm top_n')+[t.top_hit]+[100*x for x in count(ti.loc[(label,'primary',group,'top_hit')],'estimate lo hi')]+[h.alarm]+[100*x for x in count(ti.loc[(label,'healthy',group,'alarm')],'estimate lo hi')]+count(t,'hit wrong')+extra
        nn,err=check(j,' '.join(z),vals)
        records.append(dict(kr_line=j,source_line=n,section=group,method=method if group=='main' else 'A0',key=label,metrics=nn,max_rounding=err))
    assert len(records)==127 and sum(r['section']=='main' for r in records)==93
    table('kr_lines',records)
    return sum(r['metrics'] for r in records)
def main():
    v=jsonof(D/'submitted.json')
    assert sha(D/'proposals.csv')==v['digest'] and sha(D/'candidate.py')==v['script'] and sha(D/'location.py')==v['adapter']
    assert rows(T/'split.csv')==[r for r in rows(S/'T03-B/split.csv') if r['role']=='dev']
    doc_fields=document()
    ref=get(T/'cases.csv')
    assert len(ref)==111600 and not ref.duplicated(['g','row','condition','method']).any()
    meta=['g','row'];base=ref[(ref.condition=='geo10')&(ref.method=='A0')].sort_values(meta).reset_index(drop=True)
    pred=get(D/'proposals.csv').sort_values(meta).reset_index(drop=True)
    assert len(pred)==1200
    for k in meta+['top','first','tol_ok','group_n']:assert pred[k].equals(base[k]),k
    ma=float(abs(pred.score-base.score).max())
    good=base['first']!=''
    md=float(abs(pred.loc[good,'rate'].astype(float)-base.loc[good,'rate'].astype(float)).max())
    assert ma<1e-9 and md<1e-10 and (pred.loc[~good,'rate']=='').all()
    p=pred.merge(base[meta+['scope','member','member2','fold','scale','design']],on=meta,validate='one_to_one')
    thresholds=get(T/'thresholds.csv')
    cuts=[];limit=[]
    for f in range(3):
        fit=p[(p.scope=='healthy')&(p.fold==(f+1)%3)]
        k=float(sorted(fit.score)[114])
        r=thresholds.query("condition=='geo10' and method=='A0' and fold==@f").iloc[0]
        assert set(r['keys'].split('|'))==set(fit.g+'r'+fit.row.astype(str))
        assert len(fit)==120 and abs(k-r.cut)<1e-10
        cuts.append(dict(fold=f,cal=(f+1)%3,n=len(fit),old=r.cut,rebuilt=k,keys=r['keys']))
        limit.append(k)
    table('candidate_cuts',cuts)
    p['alarm']=((p.score>p.fold.map(dict(enumerate(limit))))&(p.tol_ok==1)).astype(int)
    p['raw_top']=[int(bool(a) and a in t.split('|') and (not b or b in t.split('|'))) for a,b,t in zip(p.member,p.member2,p.top)]
    p['top_hit']=p.alarm*p.raw_top
    p['hit']=p.alarm*((p.member!='')&(p.member2=='')&(p['first']==p.member))
    for k in ['alarm','raw_top','top_hit','hit']:assert np.array_equal(p[k].astype('int64'),base[k]),k
    rr=p[p.scope=='primary'];h=p[p.scope=='healthy']
    values=[int(h.alarm.sum())]+[int(rr[k].sum()) for k in ['alarm','raw_top','top_hit','hit']]
    assert values==[17,26,14,6,4]
    table('candidate_decisions',p)
    original=get(T/'results.csv').query("scope=='primary'").set_index(['condition','method'])
    action=get(T/'action/run01/cases.csv')
    alt=[('main',l,m,d) for (l,m),d in ref.groupby(['condition','method'])]+[('action',a,'A0',d) for a,d in action.groupby('arm')]
    gains=[];delta=[];index=base.scope=='primary';health=base.scope=='healthy'
    for source,label,m,z in alt:
        z=z.sort_values(meta).reset_index(drop=True)
        for col in ['g','row','member','member2','fold','scope']:assert np.array_equal(z[col],base[col])
        assert len(z)==1200 and z.failed.sum()==0
        raw=np.array([bool(member) and member in t.split('|') for member,t in zip(z.member,z.top)])
        assert np.array_equal(raw[index],z.raw_top[index])
        assert np.array_equal((z.score>z.cut)&(z.tol_ok==1),z.alarm)
        assert np.array_equal((raw&(z.alarm==1)&(z.refusal==0))[index],z.top_hit[index])
        prev=(base.top_hit==1)&index;new=(z.top_hit==1)&index
        common=((z.score>base.cut)&(z.tol_ok==1))
        alt_hit=common&raw&(z.group_n<=3)&(z.group_n>0)&index
        gain=new&~prev
        record=dict(series=source,condition=label,method=m,n=int(index.sum()),raw=int(raw[index].sum()),missed=int((~raw)[index].sum()),
             top=int(new.sum()),fp=int(z.alarm[health].sum()),gain=int(gain.sum()),loss=int((prev&~new).sum()),
             previously_out=int((gain&(base.raw_top==0)).sum()),previously_in=int((gain&(base.raw_top==1)).sum()),
             at_base_cut=int(alt_hit.sum()),fp_at_base_cut=int(common[health].sum()),
             cut_gain=int((new&~alt_hit).sum()),cut_loss=int((alt_hit&~new).sum()))
        if source=='main':
            u=original.loc[(label,m)]
            assert [record[k] for k in ['raw','top','fp']]==[u.raw_top,u.top_hit,u.false_alarm]
        gains.append(record)
        if source=='action' or (m=='A0' and label in ['geo100','fix01','joint','geo50','strain']):
            for i in z[(prev!=new)|(new!=alt_hit)].index:
                delta.append(dict(series=source,condition=label,g=z.g[i],row=z.row[i],true_member=z.member[i],base_top=base.top[i],new_top=z.top[i],
                   base_score=base.score[i],new_score=z.score[i],base_cut=base.cut[i],new_cut=z.cut[i],base_hit=int(prev[i]),with_old_cut=int(alt_hit[i]),new_hit=int(new[i])))
    table('nomination',gains);table('changed_keys',delta)
    a0={i['condition']:i for i in gains if i['series']=='main' and i['method']=='A0'}
    for name,expected in [('geo100',[34,0,31]),('fix01',[62,0,60]),('joint',[47,0,43])]:
        assert [a0[name][k] for k in ('gain','loss','previously_out')]==expected
    peak=max(i['raw'] for i in gains if i['series']=='main')
    assert peak==79 and max(i['top'] for i in gains)<288
    return dict(KR_rows=127,KR_numbers=doc_fields,base=values,max_score_diff=ma,max_amplitude_diff=md,main_max_nomination=peak)
