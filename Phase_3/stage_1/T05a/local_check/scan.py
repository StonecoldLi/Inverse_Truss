"""Post hoc, identical computation on all six available load pairs; magnitudes remain unknown."""
def main():
    offsets,data=db()
    out=[];trade=[]
    z=NormalDist().inv_cdf(.995)
    for m,e in env.items():
        c=1000*float(e['env'])/(float(specs[m]['E'])*float(specs[m]['A']))
        for pair in itertools.combinations(loads,2):
            first,second=sorted(pair,key=lambda x:float(e['N_'+x]))
            sub=defaultdict(list)
            for (rod,ld,q),block in data.items():
                if rod==m and ld in pair and q[0]=='coupled':
                    # Relabel as first and second in the original contrast implementation.
                    for (d,r),v in block.items():sub['C06' if ld==first else 'WX',d,r].append(v)
            assert len(sub)==36
            for eta in (0,.01,.02):
                t=extremes(m,eta,c,sub,offsets)
                for drift in [0,1]:
                    b=limits(t,c,1,drift,'independent','shared')
                    gap=b['signal_gap']
                    pos=b['bow_ylo']-b['straight_yhi']-2*math.sqrt(2)*.05*z
                    cycles=math.floor((2*z*b['contrast_sd']/gap)**2)+1 if gap>0 and pos>0 else ''
                    out.append(dict(member=m,first=first,second=second,N_change=float(e['N_'+second])-float(e['N_'+first]),
                        eta=eta,drift=drift,noise=1,z=z,**b,position_gap_mm=pos,cycles=cycles,total_reads=15*cycles+2 if cycles else ''))
    for v in rows('balance_limits.csv'):
        if v['member']!='322' or v['multiplier']!='1.0' or v['reference']!='shared' or v['drift']!='1' or v['dependence']!='independent' or v['eta']!='0.01':continue
        gap=float(v['signal_gap'])
        h=(gap/(2*float(v['z'])*float(v['contrast_sd'])))**2
        for corr in [0,.01,.05,.1,.2,.3,.5]:
            n=math.floor((1-corr)/(h-corr))+1 if h>corr else ''
            if n:
                assert gap>2*float(v['z'])*float(v['contrast_sd'])*math.sqrt(corr+(1-corr)/n)
            for j in [3,4,5,6,8,10,16,20,32]:
                eff=corr+(1-corr)/j
                remaining=gap-2*float(v['z'])*float(v['contrast_sd'])*math.sqrt(eff)
                trade.append(dict(noise=v['noise'],z=v['z'],between_round_corr=corr,min_rounds=n,reads=15*n+2 if n else '',
                     max_corr_for_any_rounds=h,cycles=j,effective_repeats=1/eff,extra_system_allowance_each=max(0,remaining/2),
                     margin=remaining,passes=int(remaining>0)))
    table('load_pairs.csv',out);table('round_dependence.csv',trade)
    assert len(out)==144 and len(trade)==378
    for m in specs:
        rows1=[q for q in out if q['member']==m and q['eta']==.01 and q['drift']==1]
        print(m,[(r['first'],r['second'],round(r['signal_gap'],3),r['cycles']) for r in rows1])
    print([(q['between_round_corr'],q['min_rounds']) for q in trade if q['noise']=='1' and q['cycles']==5 and q['z'].startswith('2.575')])
