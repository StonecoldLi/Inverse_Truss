"""Forward external-program and equation checks only. No unknown-site classification."""
def main():
    b=rows('balance_limits.csv')
    rule=next(r for r in b if r['member']=='322' and float(r['eta'])==.01 and r['multiplier']=='1.0' and r['reference']=='shared'
       and r['drift']=='1' and r['noise']=='1' and r['dependence']=='independent' and r['z'].startswith('2.575'))
    c=float(rule['coefficient'])
    pair=rows('native_fields.csv')
    views={}
    for v in pair:
        m=int(v['member']);ld=v['load']
        if not (m==322 and v['alpha']=='1' and ld in ['C06','WX'] and v['factor']=='1' and float(v['ratio']) in [0,.005]):continue
        # Only use the paired cases under the same load path and shape.
        if ld=='C06' and not (13<=int(v['case'])<=24):continue
        n=int(v['n']);tag=v['case']
        fld=np.loadtxt(R/'commercial01'/('field'+tag+'.txt'))
        raw=np.loadtxt(R/'commercial01'/('meas'+tag+'.txt'))
        # Independently clip the original 100 mm chord-coordinate gauge using two-point integration.
        L=fld[-1,1]
        integral=np.zeros(2)
        for a,bb,t in zip(fld[:-1],fld[1:],raw):
            x1=max(a[1],L*.5-.05);x2=min(bb[1],L*.5+.05)
            if x2<=x1:continue
            J=math.hypot(bb[1]-a[1],bb[2]-a[2])/(bb[1]-a[1])
            for j in [-1,1]:
                x=.5*(x1+x2+j*(x2-x1)/math.sqrt(3))
                frac=(x-a[1])/(bb[1]-a[1])
                integral+=.5*(x2-x1)*J*(t[[1,3]]*(1-frac)+t[[2,4]]*frac)
        p=float(v['initial_plus_mm'])*.001;q=float(v['initial_minus_mm'])*.001
        ng=(p+q)/2
        rad=float(v['D'])/2
        plus=(integral[0]-rad*integral[1])/p*1e6
        minus=(integral[0]+rad*integral[1])/q*1e6
        assert abs(plus-float(v['plus_ue']))<1.e-8 and abs(minus-float(v['minus_ue']))<1.e-8
        mean=(plus+minus+2*integral[0]/ng*1e6)/4
        item=dict(native_case=tag,mean=mean,dx=fld[-1,3]*1e3,y=(fld[n//2,2]+fld[n//2,4])*1e3,
            side=plus-minus)
        key=(n,float(v['d']),float(v['ratio']),ld)
        assert key not in views
        views[key]=item
    assert len(views)==24
    def contrast(a,b):
        assert set(a)==set(b)=={'native_case','mean','dx','y','side'}
        return dict(axial=b['mean']-a['mean'],corrected=b['mean']-a['mean']+c*(b['dx']-a['dx']),
            bend=abs(b['side']-a['side']),position=abs(a['y']))
    boxes=[v for v in rows('balance_boxes.csv') if v['member']=='322' and v['eta']=='0.01' and v['multiplier']=='1.0']
    physical=rows('band_boxes.csv')
    values=[]
    for n,d,r in itertools.product([64,128],grid,[0,.005]):
        y=views[n,d,r,'C06'];w=views[n,d,r,'WX']
        q=contrast(y,w)
        box=next(v for v in boxes if float(v['d'])==d and float(v['bow'])==r)
        within=float(box['low'])<=q['corrected']<=float(box['high']) and float(box['ylo'])<=q['position']<=float(box['yhi'])
        def contains(v):
            return all(float(v[f+'_low'])<=q[key]<=float(v[f+'_high']) for f,key in [('ax','axial'),('bend','bend'),('mid','position')])
        sub=[v for v in physical if float(v['d'])==d and float(v['bow'])==r and float(v['alpha_left'])<=1<=float(v['alpha_right'])]
        assert len(sub)==2
        values.append(dict(C06=y['native_case'],WX=w['native_case'],n=n,ratio=r,d=d,**q,
            within_balance=int(within),within_three_readout=int(any(map(contains,sub)))))
    table('native_contrasts.csv',values)
    # Direct evaluation at arbitrary orientations, returning to the reference fibre lengths.
    gauge={(int(v['member']),float(v['abs_bow'])):v for v in rows('gauges.csv')}
    points=np.arange(361)*math.pi/180
    C=np.stack((np.cos(points),np.sin(points)))
    tested=0;maxerr=0.;orient=0.
    for q in [*rows('states.csv'),*rows('joint_extra.csv'),*rows('midpoint.csv')]:
        if q['scheme']!='coupled' or q['load'] not in ('C06','WX'):continue
        m=int(q['member']);d=float(q['d']);r=float(q['abs_bow'])
        v=gauge[m,r]
        S=float(v['center_mm']);o=float(v['offset'])
        mu=float(q['center_ue']);f=float(q['flex_ue'])
        u=(float(q['plus_ue'])*float(v['plus_mm'])+float(q['minus_ue'])*float(v['minus_mm']))/(2*S)
        v1=(float(q['plus_ue'])*float(v['plus_mm'])-float(q['minus_ue'])*float(v['minus_mm']))/(2*S)
        direct=((u+v1*C)/(1-o*C)+(u-v1*C)/(1+o*C)).sum(axis=0)/4
        l=(mu+(mu+f*o)/(1-o*o))/2
        h=(mu+.5*o*f)/(1-.5*o*o)
        maxerr=max(maxerr,max(abs(direct.max()-max(l,h)),abs(direct.min()-min(l,h))))
        orient=max(orient,direct.max()-direct.min())
        tested+=len(points)
    assert maxerr<1.e-9
    # Reproduce the minimum repetition inequality for every method row, including non-solutions.
    for v in b:
        diff=float(v['signal_gap'])
        z=float(v['z']);sigma=float(v['contrast_sd'])
        if not v['cycles']:
            assert diff<=0 or float(v['position_gap_mm'])<=0
        else:
            n=int(v['cycles'])
            assert diff>2*z*sigma/math.sqrt(n)
            assert n==1 or diff<=2*z*sigma/math.sqrt(n-1)
            assert n*int(v['reads_per_cycle'])+2==int(v['total_reads'])
    receipt=dict(native_pairs=len(values),balance_matches=sum(v['within_balance'] for v in values),
        three_readout_matches=sum(v['within_three_readout'] for v in values),angular_tests=tested,max_mean_range_ue=orient,
        max_angular_extreme_difference_ue=maxerr,cost_checks=len(b))
    dump('validation.json',receipt)
    print(receipt)
