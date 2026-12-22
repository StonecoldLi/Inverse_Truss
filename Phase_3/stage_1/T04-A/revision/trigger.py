"""Retrospective thinning of existing triggered cases. Never synthesize an unobserved action."""
execute(D/'measures.py',globals())
def main():
    a=read(T/'action/run01/cases.csv')
    arms={k:u.sort_values(['g','row']).reset_index(drop=True) for k,u in a.groupby('arm')}
    b=arms['base'];validate(b)
    base_cuts={f:threshold(b,f)[0] for f in range(3)}
    out=[];gates=[];scores=[];effects=[]
    res={}
    for arm,z in arms.items():
        if arm=='base':continue
        validate(z)
        for col in ['g','row','member','member2','scope','fold','trigger']:assert b[col].equals(z[col])
        assert np.array_equal(z.read_add,z.trigger)
        assert np.array_equal(b.trigger,((b.score>4)&(b.tol_ok==1)))
        for rule,order in [('original',0),('q85',102),('q90',108)]:
            partial=[]
            for f in range(3):
                j=(f+2)%3
                train=b[(b.fold==j)&(b.scope=='healthy')]
                assert len(train)==120 and train.g.nunique()==10
                gate=float(sorted(train.score)[order-1]) if order else 4.
                choose=(b.score>gate)&(b.trigger==1)
                assert gate>=4 and not (choose&(z.read_add==0)).any()
                # A single policy for f is applied to its calibration and evaluation rows alike.
                w=b.copy()
                use=['score','top','first','group_n','tol_ok','failed','read_add']
                w.loc[choose,use]=z.loc[choose,use]
                assert np.array_equal(w.read_add,choose)
                val,calkeys=threshold(w,f)
                chosen=classify(w[w.fold==f],val)
                gates.append(dict(arm=arm,rule=rule,eval_fold=f,gate_fold=j if order else '',rank=order or '',gate=gate,
                      gate_keys='|'.join(train.g+'r'+train.row.astype(str)) if order else '',cal_fold=(f+1)%3,
                      cut=val,cal_keys=calkeys,base_cut=base_cuts[f],delta=val-base_cuts[f]))
                if not order:
                    for key in ['score','cut','alarm','top_hit','top','hit','raw_top','refusal','read_add']:
                        assert np.array_equal(chosen[key],z.loc[chosen.index,key]),(arm,key)
                partial.append(chosen)
            u=pd.concat(partial).sort_index();validate(u)
            res[arm,rule]=u
            for t in totals(u):
                hh=u[u.scope=='healthy'];vv=u[u.scope==t['scope']]
                out.append(dict(rule=rule,arm=arm,**t,health_add=int(hh.read_add.sum()),damage_add=int(vv.read_add.sum()),
                                health_per100=100*hh.read_add.mean(),damage_per100=100*vv.read_add.mean()))
            scores.append(u[['g','row','fold','scope','score','top','tol_ok','cut','alarm','raw_top','top_hit','hit','read_add']].assign(rule=rule,arm=arm))
    for (arm,rule),u in res.items():
        comps=[('base',b,'base')]
        if rule!='original':comps.append((arm,res[arm,'original'],'original'))
        if arm.endswith('_active'):
            alt=arm.replace('_active','_random')
            comps.append((alt,res[alt,rule],rule))
        for other,z,right in comps:
            effects.extend(dict(arm=arm,rule=rule,reference=other,reference_rule=right,**r) for r in diff(u,z))
    t=pd.DataFrame(gates);changes=t[t.rule=='original'].delta
    assert len(gates)==81 and len(out)==81 and len(scores)==27
    table('trigger_cuts',t);table('trigger_summary',out);table('trigger_pairs',effects)
    table('trigger_keys',pd.concat(scores,ignore_index=True))
    return dict(replayed_original=10800,base=1200,thinned=21600,up=int((changes>0).sum()),down=int((changes<0).sum()))
