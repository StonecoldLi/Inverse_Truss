"""Known rods only. Axis-independent envelopes, raw load contrast and worst-case supports."""
def label(d,r):return ('BM' if d else 'B') if r else ('M' if d else 'H')
def envelopes():
    offsets={(int(q['member']),float(q['abs_bow'])):float(q['offset']) for q in rows(L/'gauges.csv')}
    saved={(int(q['member']),float(q['d']),float(q['bow'])):q for q in rows(L/'balance_boxes.csv') if q['eta']=='0.01' and q['multiplier']=='1.0'}
    source_rows=defaultdict(list)
    for path in ['states.csv','joint_extra.csv','midpoint.csv']:
        for r in rows(L/path):
            if r['scheme']!='coupled' or r['load'] not in ['C06','WX','C11'] or float(r['factor']) not in cfg['factor']:continue
            m=int(r['member'])
            if r['load']=='C11' and m!=233:continue
            assert r['valid']=='1' and float(r['peak'])<.002
            source_rows[m,float(r['d']),float(r['abs_bow']),r['load']].append(r)
    out=[];maxgap=0.
    for m,e in env.items():
        u=1.e6/(float(specs[m]['E'])*float(specs[m]['A']))
        c=float(e['env'])*u/1000
        for d,r in itertools.product(cfg['d'],cfg['abs_bow']):
            o=offsets[m,r]
            bounds={}
            for load in (['C06','WX','C11'] if m==233 else cfg['loads']):
                part=source_rows[m,d,r,load]
                names={(float(q['alpha']),float(q['factor']),q['shear'])for q in part}
                assert len(names)==len(part)==(90 if m==322 else 18)
                all_limits=[]
                for q in part:
                    a,b,x,N,y=[float(q[s]) for s in ('center_ue','flex_ue','dx_mm','reaction_N','mid_mm')]
                    v0=(a+(a+o*b)/(1-o*o))*.5
                    v1=(a+.5*o*b)/(1-.5*o*o)
                    err=.5+max(float(q['grid_plus_ue']),float(q['grid_minus_ue']))*(1+abs(o))/(1-abs(o))
                    ex=c*(.002+float(q['grid_dx_mm']))
                    en=u*(cfg['force_guard_N']+float(q['grid_reaction_N']))
                    ey=.005+float(q['grid_mid_mm'])
                    lo=min(v0,v1)-err;hi=max(v0,v1)+err
                    all_limits.append([lo+c*x-ex,hi+c*x+ex,lo-u*N-en,hi-u*N+en,max(y-ey,0.),y+ey,lo,hi,
                                      N-en/u,N+en/u,x-ex/c,x+ex/c])
                arr=np.array(all_limits)
                bounds[load]=[(min(arr[:,j]),max(arr[:,j+1])) for j in range(0,12,2)]
            for second in (['WX','C11'] if m==233 else ['WX']):
                a=bounds['C06'];b=bounds[second]
                box=dict(member=m,second=second,d=d,r=r,kind=label(d,r),coef=c,ue_per_N=u,n_alpha=len(names)//6)
                for j,k in enumerate('VFYU'):
                    box[k+'lo'],box[k+'hi']=a[j] if k=='Y' else (b[j][0]-a[j][1],b[j][1]-a[j][0])
                for ld,fr in [('C06',a),('other',b)]:
                    for j,k in [(4,'N'),(5,'dx')]:
                        box[ld+'_'+k+'lo'],box[ld+'_'+k+'hi']=fr[j]
                if second=='WX':
                    old=saved[m,d,r]
                    maxgap=max(maxgap,*[abs(box[k]-max(0.,float(old[n])) if k=='Ylo' else box[k]-float(old[n]))
                                     for k,n in zip(['Vlo','Vhi','Ylo','Yhi'],['low','high','ylo','yhi'])])
                out.append(box)
    assert maxgap<1e-9 and len(out)==90
    table('support.csv',out)
    print('Original V,Y max difference',maxgap)
    return out
def main():
    z=NormalDist().inv_cdf(cfg['quantile'])
    boxes=envelopes()
    modes=[('V','VY',50),('raw','UY',50),('reaction0','FY',0),('reaction50','FY',50),('both50','VFY',50)]
    cases=[('shared',1,r,n) for r in [0,.01,.1] for n in [4,5,8,9,10]]
    cases+=[('fresh',1,0,10),('shared',2,0,20)]
    cases+=[('shared',1,0,n)for n in (2,3,43,44)]+[('shared',1,.1,3)]
    results=[];pairrows=[];targets=[];limits=[];budgets=[]
    for m,e in env.items():
        a=[v for v in boxes if v['second']=='WX' and v['member']==m]
        assert len(a)==18
        c=a[0]['coef'];u=a[0]['ue_per_N']
        for method,channels,bound in modes:
            # Within-frame equicorrelation among the four strain gauges. End distance is independent.
            # For F, 50 N is a per-frame absolute bound, not a standard deviation.
            err={k:{'V':1+c*.002,'U':1.,'Y':0.,'F':1+2*bound*u}[k] for k in channels}
            st={k:{'V':math.hypot(2.5*math.sqrt(1.3),c*.02),'U':2.5*math.sqrt(1.3),'F':2.5*math.sqrt(1.3),'Y':math.sqrt(2)*.05}[k] for k in channels}
            work=4+int('V' in channels)+int('F' in channels)
            # Fixed, signed contrast WX minus C06. Also present the best of either orientation for the same statistic.
            direction=1 if float(e['N_WX'])>=float(e['N_C06']) else -1
            for ref,noise,rho,n in cases:
                frames=3 if ref=='shared' else 4
                w=math.sqrt((frames-1 if frames==3 else 4)*(rho+(1-rho)/n))
                pads={k:err[k]+z*noise*st[k]*(1 if k=='Y' else w) for k in channels}
                flag=[True]*18
                kinds=['H','M','B','BM']
                pairs={p:True for p in itertools.combinations(kinds,2)}
                local=[]
                for i,j in itertools.combinations(range(18),2):
                    f,g=a[i],a[j]
                    if f['kind']==g['kind']:continue
                    p=tuple(sorted((f['kind'],g['kind']),key=kinds.index))
                    slacks={k:max(g[k+'lo']-f[k+'hi'],f[k+'lo']-g[k+'hi'])-2*pads[k] for k in channels}
                    works=any(val>0 for val in slacks.values())
                    if not works:flag[i]=flag[j]=pairs[p]=False
                    if method in ['V','reaction50','both50'] and (rho,n) in [(0,4),(0,5),(.1,8),(.1,9)]:
                        local.append(dict(member=m,method=method,reference=ref,noise=noise,round_corr=rho,cycles=n,
                            pair='/'.join(p),d1=f['d'],bow1=f['r'],d2=g['d'],bow2=g['r'],
                            V_gap=slacks.get('V',''),F_gap=slacks.get('F',''),Y_gap=slacks.get('Y',''),separated=int(works)))
                pairrows+=local
                K={(r['d'],r['r']):good for r,good in zip(a,flag)}
                state=sum((2 if r['r'] else 1)*ok for r,ok in zip(a,flag))
                groups=sum(2*int(all(K[i,j] for i,j in [(0,0),(d,0),(0,r),(d,r)])) for d in [.1,.25] for r in cfg['abs_bow'][1:])
                unit=dict(member=m,method=method,reference=ref,noise=noise,round_corr=rho,cycles=n)
                assert (state==33)==(groups==20)==all(pairs.values())
                counts={kind:sum((2 if r['r'] else 1)*ok for r,ok in zip(a,flag) if r['kind']==kind)for kind in kinds}
                G={}
                for k in channels:
                    test='r' if k=='Y' else 'd'
                    a0=[q for q in a if not q[test]];a1=[q for q in a if q[test]]
                    pos=min(q[k+'lo']for q in a1)-max(q[k+'hi']for q in a0)
                    neg=min(q[k+'lo']for q in a0)-max(q[k+'hi']for q in a1)
                    G[k]=max(pos,neg)-2*err[k]
                    if k!='Y' and len(channels)==2 and ref=='shared' and noise==1 and rho==0 and n==5:
                        sigma=math.sqrt(2)*st[k];gap=G[k]
                        crit=(gap/(2*z*sigma))**2 if gap>0 else 0.
                        nmin=math.floor(1/crit)+1 if crit else ''
                        limits.append(dict(member=m,method=method,nominal_force_direction=direction,
                            direct_gap=pos-2*err[k],reversed_gap=neg-2*err[k],best_gap=gap,sd=sigma,
                            independent_min=nmin,reads=(3*work*nmin+2 if nmin else ''),corr_limit=crit,
                            max_force_error_per_load_N_if_no_noise=(gap/(4*u) if method=='reaction0' and gap>0 else '')))
                        if m==322 and method=='V':
                            for j in [4,5,6,8,9,10,16,20]:
                                for correlation in [0,.01,.1]:
                                    margin=gap-2*z*sigma*math.sqrt(correlation+(1-correlation)/j)
                                    budgets.append(dict(member=m,cycles=j,reads=15*j+2,round_corr=correlation,
                                        corr_upper_open=(crit-1/j)/(1-1/j),margin_ue=margin,extra_per_side_ue=margin/2,
                                        conditional_extra_end_mm=margin/(2*c),passes=int(margin>0)))
                assert G['Y']-2*pads['Y']>0
                results.append(dict(**unit,reads=work*frames*n+2,V_pad=pads.get('V',''),F_pad=pads.get('F',''),Y_pad=pads['Y'],
                    pairs=sum(pairs.values()),states=state,groups=groups,**counts,**{k1+k2:int(v) for (k1,k2),v in pairs.items()}))
                for i,v in enumerate(a):
                    targets.append(dict(**unit,d=v['d'],abs_bow=v['r'],kind=v['kind'],weight=2 if v['r'] else 1,certified=int(flag[i])))
    table('results.csv',results);table('key_pairs.csv',pairrows);table('states_certified.csv',targets)
    table('uniform.csv',limits);table('budget.csv',budgets)
    table('split.csv',[dict(**q,load_pair='C06/WX',angle='all',plane='symmetric',seeds='none') for q in env.values()])
    print(len(results),len(pairrows),len(targets))
    for v in limits:print(v['member'],v['method'],round(v['best_gap'],3),v['independent_min'])
