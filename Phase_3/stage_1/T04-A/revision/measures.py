"""Count each row only once. Bootstrap whole mother structures with fixed fold predictions."""
from functools import lru_cache
def read(path):
    return pd.read_csv(checked(path),dtype={k:str for k in ('member','member2','first','top','g','role')},keep_default_na=False,low_memory=False,float_precision='round_trip')
def groups(q):
    for scope in ['primary','strong','pair']:
        yield scope,q[q.scope==scope]
def validate(q):
    assert len(q)==1200 and not q.duplicated(['g','row']).any()
    assert (q.failed==0).all() and (q.groupby('g').fold.nunique()==1).all()
    assert q.groupby(['g','scope']).size().unstack().eq(pd.Series({'healthy':12,'primary':12,'strong':12,'pair':4})).all().all()
    v=q[q.scope.isin(['primary','strong'])]
    assert len(v.groupby(['g','role','d']))==360 and v.groupby(['g','role','d']).size().eq(2).all()
    assert q.g.tolist()==sorted(q.g.tolist())
def threshold(q,f):
    z=q[(q.fold==(f+1)%3)&(q.scope=='healthy')]
    assert len(z)==120 and z.g.nunique()==10
    return float(sorted(z.score)[114]),'|'.join(z.g+'r'+z.row.astype(str))
def classify(q,cut):
    out=q.copy()
    out['cut']=cut
    out['above']=(out.score>cut).astype(int)
    out['alarm']=out.above*out.tol_ok*(1-out.failed)
    out['refusal']=((out.group_n==0)|((out.alarm==1)&((out.group_n>3)|(out.top=='')))).astype(int)
    out['raw_top']=[int(bool(b) and b in a.split('|') and (not c or c in a.split('|'))) for a,b,c in zip(out.top,out.member,out.member2)]
    out['top_hit']=out.raw_top*out.alarm*(1-out.refusal)
    out['issued']=out.alarm*(1-out.refusal)*(out.group_n==1)*(out['first']!='')
    out['hit']=(out.issued.astype(bool)&(out['first']==out.member)&(out.member2=='')).astype(int)
    out['wrong']=out.issued-out.hit
    return out
@lru_cache(None)
def weights(n):
    ix=np.random.default_rng(11).integers(0,n,size=(2000,n))
    return np.eye(n)[ix].sum(1)/n
def boot(a):
    z=np.asarray(a)
    assert len(z)%30==0
    return np.quantile(weights(30)@z.reshape(30,-1).mean(1),[.025,.975])
def totals(z,detail=True):
    h=z[z.scope=='healthy']
    ans=[]
    for scope,v in groups(z):
        r=dict(scope=scope,health_n=len(h),fp=int(h.alarm.sum()),n=len(v))
        for k in ['above','tol_ok','raw_top','alarm','top_hit','hit','wrong','refusal','failed']:
            r[k]=int(v[k].sum())
        r['hit_given_alarm']=r['top_hit']/r['alarm'] if r['alarm'] else ''
        for name,events in [('fp',h.alarm),('top',v.top_hit),('alarm',v.alarm)]:
            r[name+'_rate']=events.mean()
            if detail:r[name+'_lo'],r[name+'_hi']=boot(events)
        ans.append(r)
    return ans
def diff(a,b):
    assert a[['g','row']].equals(b[['g','row']])
    out=[]
    for scope in ['primary','strong','pair']:
        r=dict(scope=scope)
        for k,x,s in [('fp','alarm','healthy'),('top','top_hit',scope),('alarm','alarm',scope)]:
            u=(a[x]-b[x])[a.scope==s]
            r[k+'_gain']=int((u>0).sum());r[k+'_loss']=int((u<0).sum())
            r[k+'_pp']=u.mean()*100
            r[k+'_pp_lo'],r[k+'_pp_hi']=boot(u)*100
        out.append(r)
    return out
