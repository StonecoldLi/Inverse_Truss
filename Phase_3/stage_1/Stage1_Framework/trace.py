"""Read-only, per-case decomposition. Original development folds only. Not an authorization to issue an engineering decision."""
def do_trace():
    g=sys.argv[2]
    packet=json.loads((R/'submitted.json').read_bytes())
    for f,h in packet['inputs'].items():assert sha(R/f)==h
    assert sha(R/'thresholds.csv')=='9ab61804a0c4bd62460c5dfe9a212325b36ca1397c32d871ed9625ec6a81c448'
    row=int(sys.argv[3])
    x=nominal(g)
    ix=positions()[g]['geo'][:int(x['p'])]
    tem=nominal_view(x,'geo10',ix,False)
    with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
        match=np.flatnonzero(f['row']==row)
        if len(match)!=1:raise ValueError('No authorized development record with that key')
        delta=f['delta'][match[0],ix,:].copy()
        nodes=tuple(f['nodes'][ix])
        sd=np.tile(f['sigma'],(len(ix),1))
    one=dict(delta=delta,sd=sd,valid=np.ones_like(delta,dtype=bool),nodes=nodes,loads=('C06','WX'))
    dump(log/'observation.json',dict(units='mm',sd_definition='single read',nodes=list(nodes),loads=['C06','WX'],
         delta=delta.tolist(),sd=sd.tolist(),valid=one['valid'].tolist()))
    estim,ms=estimate_one(tem,one,True)
    f=split[g]['fold']
    decision={}
    # Only the already fixed fold cut is used. No ground truth or evaluation table is loaded.
    for k,v in estim.items():
        item=next(q for q in rows(R/'thresholds.csv') if (q['method'],q['fold'],q['condition'])==(k,f,'geo10'))
        cut=float(item['cut'])
        flagged=bool(v['score']>cut and v['tol_ok'] and not v['failed'])
        refuse=bool(v['group_n']==0 or (flagged and (v['group_n']>3 or not v['top'])))
        decision[k]=dict(score=v['score'],cut=cut,alarm=flagged,abstain=refuse,
            pre_threshold=v['top'],pre_threshold_rates=v['amplitudes'],
            reported_top=v['top'] if flagged and not refuse else '',
            reported_rate=v['rate'] if flagged and not refuse and v['first'] else None)
    y=pack(tem,one)
    detail=[]
    for rod,amp in zip(estim['A0']['top'].split('|'),estim['A0']['amplitudes'].split('|')):
        if not rod:continue
        i=int(np.flatnonzero(tem['ids']==rod)[0]);d=float(amp)
        fitted=tem['U'][i]*d/(1-tem['h'][i]*d)
        detail.append(dict(rod=rod,rate=d,fitted_delta_mm=(fitted.reshape(sd.shape)*sd*math.sqrt(2)).tolist(),
                           weighted_residual=float(np.linalg.norm(y-fitted))))
    output=dict(task='development replay of ranking before K4b probability calibration',tag=split[g]['tag'],fold=f,row=row,
        loads=['C06','WX'],stations=len(ix),measured_channels=delta.size,reference_channels=delta.size,candidates=len(x['ids']),
        healthy_residual=float(np.linalg.norm(y)),A0_pre_threshold=detail,comparisons=decision)
    dump(log/'trace.json',output)
    info.update(trace=sha(log/'trace.json'),observation=sha(log/'observation.json'),elapsed_ms=ms)
    print(json.dumps(dict(g=g,row=row,fold=f,dev_only=True,A0=decision['A0']),ensure_ascii=True))
