"""Paired, known-specimen contrasts only. No classifiers, thresholds trained, or searches over members."""
import itertools
def key(r):return tuple(r[z] for z in idx)
def family(load):return 'actual' if load in matrix['loads'][:4] else 'controlled'
def vec(prefix,x):return {prefix+k:v for k,v in zip('xyz',x)}
def physical_id(r):return geometry(r)[:2]
def check_mapping(props,rows):
    # Detached observation records retain endpoint coordinates, station and positive material normal.
    layout=[]
    grid={}
    testrecords=[]
    for r in members:
        i=r['member']
        a,b,Q=geometry(r)
        grid[(a,b)]=r
        L=float(r['L'])
        R=float(r['D'])/2
        ex=Q[0]
        for ratio in matrix['ratios']['pilot']+matrix['ratios']['expanded']:
            s=float(ratio)
            prop=props[i,0.,s]
            for plane,ey in zip(['u','v'],Q[1:]):
                for chan,eg in zip(['u','v'],Q[1:]):
                    dot=round(float(ey@eg))
                    for side in [1,-1]:
                        z0=side*eg
                        path=[]
                        for x in [L/2-.05,L/2,L/2+.05]:
                            t=np.arctan(np.pi*s*np.cos(np.pi*x/L))
                            offset=z0+side*dot*((np.cos(t)-1)*ey-np.sin(t)*ex)
                            path.append(a+ex*x+ey*L*s*np.sin(np.pi*x/L)+offset*R)
                        leg=prop[('g_plus_mm' if side==1 else 'g_minus_mm') if dot else 'g_axis_mm']
                        descriptor=dict(member=i,ratio=ratio,plane=plane,diameter=chan,side=side,
                            **vec('axis_',ex),**vec('normal_',z0),**vec('g1_',path[0]),**vec('gc_',path[1]),
                            **vec('g2_',path[2]),s1_m=L/2-.05,s2_m=L/2+.05,length_mm=float(leg))
                        layout.append(descriptor)
                        assert abs(np.linalg.norm(path[1]-(a+L*ex/2+s*L*ey))-R)<1e-12
                        assert .099<float(leg)*.001<.102
                        assert np.linalg.norm(path[2]-path[0])<=float(leg)*.001+1e-10
    table('gauges.csv',layout)
    lidx={(r['member'],float(r['ratio']),r['plane'],r['diameter'],r['side']):r for r in layout}
    def address(a,b,axis,normal,plane,s,station,glen):
        r=grid[tuple(sorted((a,b)))]
        _,_,frame=geometry(r)
        if abs(abs(axis@frame[0])-1)>1e-11:raise ValueError('axis')
        matches=[(chan,k) for chan,n in zip(['u','v'],frame[1:]) for k in (1,-1) if np.linalg.norm(normal-k*n)<1.e-10]
        if len(matches)!=1:raise ValueError('normal')
        ch,k=matches[0]
        desc=lidx[r['member'],s,plane,ch,k]
        if sorted(station)!=[desc['s1_m'],desc['s2_m']] or abs(glen-desc['length_mm'])>1e-8:
            raise ValueError('station or gauge')
        return r['member'],ch,k
    by_member={r['member']:r for r in reversed(members)}
    traps=[]
    for r in members:
        a,b,Q=geometry(r)
        L=float(r['L'])
        desc=lidx[r['member'],.002,'u','u',1]
        pack=[b,a,-Q[0],Q[1],'u',.002,[L/2+.05,L/2-.05],desc['length_mm']]
        for j,k,bad in [('point',0,(999.,0.,0.)),('axis',2,Q[1]),('normal',3,Q[0]),('station',6,[L/2-.04,L/2+.05]),('gauge',7,1000.)]:
            z=pack.copy()
            z[k]=bad
            try:address(*z)
            except (KeyError,ValueError):traps.append(dict(member=r['member'],case=j,rejected=1))
            else:raise AssertionError(j)
    table('mapping_negative.csv',traps)
    for row in reversed(rows):
        i,d,s,name=key(row)
        a,b,F=geometry(by_member[i])
        mirror=number[i,float(d),-float(s),name]
        asserts=[abs(float(row[z])-float(mirror[z])) for z in ('dx_mm','center_ue','mean_ue')]
        asserts+=[abs(float(row[z])+float(mirror[z])) for z in ('dy_mm','mid_mm','flex_ue','diff_ue')]
        asserts+=[abs(float(row['plus_ue'])-float(mirror['minus_ue'])),abs(float(row['minus_ue'])-float(mirror['plus_ue']))]
        assert max(asserts)<1e-7
        for plane,dirn in zip(['u','v'],F[1:]):
            reg={}
            # Traverse in reverse order with both record endpoints swapped.
            for ch,u in zip(['v','u'],F[2:0:-1]):
                for k in [-1,1]:
                    desc=lidx[i,float(s),plane,ch,k]
                    ident=address(b,a,-F[0],u*k,plane,float(s),[desc['s2_m'],desc['s1_m']],desc['length_mm'])
                    assert ident==(i,ch,k)
                    reg[ident]=float(row[('plus_ue' if k==1 else 'minus_ue') if ch==plane else 'center_ue'])
            obs=dict(member=i,d=d,ratio=s,load=name,plane=plane,swapped_endpoints=1,matched_gauges=len(reg),
                mirror_max=max(asserts),**vec('dy_mm_',dirn*float(row['dy_mm'])))
            for ch in ['u','v']:
                obs[ch+'_plus']=reg[i,ch,1]
                obs[ch+'_minus']=reg[i,ch,-1]
                obs[ch+'_diff']=reg[i,ch,1]-reg[i,ch,-1]
                assert abs(obs[ch+'_diff']-(float(row['diff_ue']) if ch==plane else 0.))<1e-8
            testrecords.append(obs)
    table('physical_readings.csv',testrecords)
    return dict(bindings=len(layout),oriented_rows=len(testrecords),gauge_reads=4*len(testrecords),
        negative=len(traps),mirror_max=max(r['mirror_max'] for r in testrecords))
def converge(rows,conv):
    bykey={key(r):r for r in rows}
    results=[]
    for (family_name,contrast),block in group([dict(**r,family=bykey[key(r)]['family']) for r in conv],['family','contrast']).items():
        for col in sd:
            ratios=[float(a[col+'_rel']) for a in block if a[col+'_rel']]
            mx=max(block,key=lambda a:float(a[col+'_max']))
            results.append(dict(family=family_name,contrast=contrast,quantity=col,n=len(block),
                passed=sum(col not in a['exceptions'].split('|') for a in block),
                max_abs=float(mx[col+'_max']),abs_limit=sd[col]*.1,n_nonzero=len(ratios),
                max_rel=max(ratios,default=''),rel_limit=.01,
                max_abs_key='/'.join(key(mx))))
    table('convergence.csv',results)
def reversals(rows):
    calls=[]
    by=group(rows,['member','d','ratio','a','b'])
    for (i,d,s,a,b),block in by.items():
        x,y,unloaded=sorted(block,key=lambda r:int(r['knot']))
        m1=number[i,float(d),float(s),a]
        m2=number[i,float(d),float(s),b]
        N1,N2=-float(x['reaction_N']),-float(y['reaction_N'])
        k1,k2=float(x['N']),float(y['N'])
        def state(f1,f2,cut):
            if min(abs(f1),abs(f2))<cut:return 'weak'
            return 'reverse' if f1*f2<0 else 'same'
        for cut in (100,1000):
            assert state(N1,N2,cut)==state(k1,k2,cut)
        assert abs(float(unloaded['reaction_N']))<1e-5 and max(float(z['error_sd']) for z in block)<.1
        calls.append(dict(member=i,d=d,ratio=s,family=family(a),a=a,b=b,
            N1=k1,N2=k2,beam_N1=N1,beam_N2=N2,at100=state(N1,N2,100),at1000=state(N1,N2,1000),
            diff1_ue=x['diff_ue'],diff2_ue=y['diff_ue'],dy1_mm=x['dy_mm'],dy2_mm=y['dy_mm'],
            valid=int(m1['domain']==m2['domain']=='inside'),cycle_error_sd=max(float(z['error_sd']) for z in block)))
    table('reversal.csv',calls)
    return len(calls)
def main():
    global number
    ts=time.perf_counter()
    rows=[]
    props={}
    conv=[]
    cyc=[]
    for job in ['pilot','expanded']:
        chk=json.loads(Path(job+'_checks.json').read_bytes())
        assert not chk['failed'] and sha(job+'.csv')==chk['sha']
        assert all(sha(k)==h for k,h in chk['inputs'].items())
        rows.extend(read(job+'.csv'))
        for p in read(job+'_properties.csv'):
            props[p['member'],float(p['d']),float(p['ratio'])]=p
        conv.extend(read(job+'_convergence.csv'))
        cyc.extend(read(job+'_cycles.csv'))
    number={(r['member'],float(r['d']),float(r['ratio']),r['load']):r for r in rows}
    assert len(number)==len(rows)==1320 and len(props)==132 and len(conv)==5280
    assert all(r['ok']=='1' for r in conv)
    table('split.csv',[dict(**r,role='controlled_only',prior_use='dev_design',seed='none',
        nominal_force='C06|C11|WX|WmX',prescribed='C05|T05|C15|T15|C30|T30',gauge_station='X=L/2 +/- 0.05 m',planes='u|v') for r in members])
    limits=[dict(**{k:r[k] for k in idx},family=r['family'],issue='strain_limit',peak=r['peak_path'],action='no_physical_inference') for r in rows if r['domain']!='inside']
    table('failures.csv',limits)
    for fam in ['actual','controlled']:table(fam+'.csv',[r for r in rows if r['family']==fam])
    info=check_mapping(props,rows)
    info['cycles']=reversals(cyc)
    converge(rows,conv)
    diff={key(r)+(r['contrast'],):r for r in conv}
    exp=[]
    margin={}
    selected=['dx_mm','dy_mm','mid_mm','plus_ue','minus_ue','mean_ue','diff_ue']
    for channel in selected:
        noise=sd[channel]*(1 if channel=='mid_mm' else np.sqrt(2))
        exp.append(dict(channel=channel,sd_single=sd[channel],sd_observation=noise,
            nonoverlap_without_grid=2*matrix['z_interval']*noise))
        for r in rows:
            margin[key(r),channel]=matrix['z_interval']*noise+sum(float(diff[key(r)+(tag,)][channel+'_end']) for tag in ['mesh8_16','step8_16'])
    table('measurement.csv',exp)
    pairs=[]
    full=[]
    for member,d,s,name in number:
        if not d or not s:continue
        hypotheses=[number[member,f,v,name] for f,v in [(0,0),(d,0),(0,s),(d,s)]]
        assert [r['mechanism'] for r in hypotheses]==['H','M','B','BM']
        assert len({r['N'] for r in hypotheses})==1
        quartet=dict(member=member,load=name,family=family(name),direction='T' if float(hypotheses[0]['N'])>0 else 'C',
            d=d,ratio=s,denom=round(1/abs(s)),N=hypotheses[0]['N'])
        scores=[]
        for a,b in itertools.combinations(hypotheses,2):
            pair=a['mechanism']+'_'+b['mechanism']
            valid=a['domain']==b['domain']=='inside'
            score=dict(**quartet,pair=pair,valid=int(valid))
            for col in selected:
                val=float(b[col])-float(a[col])
                guard=margin[key(a),col]+margin[key(b),col]
                score[col+'_delta']=val
                score[col+'_bound']=guard
                score[col]=int(valid and abs(val)>guard)
            score['two_sides']=int(any(score[z] for z in ['plus_ue','minus_ue','mean_ue','diff_ue']))
            for field,use in [('mean_diff',['mean_ue','diff_ue']),('increments',['two_sides','dx_mm','dy_mm']),('with_direct',['increments','mid_mm'])]:
                score[field]=int(any(score[z] for z in use))
            scores.append(score)
            pairs.append(score)
        full.append(dict(**quartet,valid=int(all(z['valid'] for z in scores)),
            **{channel:int(all(z[channel] for z in scores)) for channel in selected+['two_sides','mean_diff','increments','with_direct']}))
    table('contrasts.csv',pairs)
    table('quartets.csv',full)
    assert len(pairs)==4800 and len(full)==800
    results=[]
    def summary(block,kind,level):
        for (fam,pair,z),a in group([dict(**r,split=str(r[level]) if level else 'all') for r in block],['family','pair','split']).items():
            results.append(dict(family=fam,test=kind,pair=pair,axis=level or 'all',level=z,
                total=len(a),eligible=sum(r['valid'] for r in a),out_of_range=sum(1-r['valid'] for r in a),
                **{k:sum(r[k] for r in a) for k in selected+['two_sides','mean_diff','increments','with_direct']}))
    for level in ('','denom','member','d','load','direction'):
        summary(pairs,'pair',level)
        summary([dict(**x,pair='six_of_six') for x in full],'quartet',level)
    table('results.csv',results)
    sub=[]
    for (fam,dnm,pair),g in group([r for r in pairs if r['pair'] in ('H_B','B_BM','M_B','M_BM')],['family','denom','pair']).items():
        for channel in ('dy_mm','diff_ue','mean_ue','dx_mm','mid_mm'):
            allowed=[r for r in g if r['valid']]
            weakest=min(allowed,key=lambda r:abs(r[channel+'_delta']))
            strongest=max(allowed,key=lambda r:abs(r[channel+'_delta']))
            sub.append(dict(family=fam,denom=dnm,pair=pair,channel=channel,n=len(g),eligible=len(allowed),
                low=abs(weakest[channel+'_delta']),high=abs(strongest[channel+'_delta']),
                weak_key='/'.join(map(str,key(weakest))),strong_key='/'.join(map(str,key(strongest))),
                passed=sum(r[channel] for r in allowed)))
    table('channel_ranges.csv',sub)
    # H/B is repeated across the two modulus comparisons; avoid doubling this denominator.
    unrep=[r for r in pairs if r['pair']=='H_B' and r['d']==.1]
    assert len(unrep)==400
    table('bow_effect.csv',unrep)
    info.update(states=len(rows),limits=len(limits),quartets=len(full),pairs=len(pairs),summary_rows=len(results),
        numeric_failures=0,wind_reversed=[r['member'] for r in members if float(r['N_WX'])*float(r['N_WmX'])<0])
    save('analysis.json',info)
    timing('postprocess',ts,len(rows))
    return info
