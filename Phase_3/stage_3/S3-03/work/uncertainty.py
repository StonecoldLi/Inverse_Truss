"""Historical B_cont sensitivity only. No inference, no file writes or new observations.
The caller pins the archives, freezes actions, and runs this module in the evaluator.
"""
import csv
import numpy as np

N = 60000
LAYOUTS = ('z_55', 'xyz_35')
QS = ('4', '2', '1', '0.5', '0.2', '0.1', '0.05')
PRIMARY = ('4', '0.5')
P_PCT = (.1, 1, 5, 10)
MOTHER = (326120307, 31, 10000)
CAL = (326120308, 32, 1000)
RANK = (57600, 59700)


def _need(condition, reason):
    if not condition:
        raise ValueError('uncertainty: '+reason)


def _generator(spec, b):
    ss = np.random.SeedSequence(spec[0], spawn_key=(spec[1], b, 1, 0, 0))
    return np.random.Generator(np.random.PCG64(ss))


def _row(spec, layout, q, metric, unit, weight, v, invalid='undefined'):
    # Entry zero is always the point estimate, never a bootstrap replicate.
    v = np.asarray(v, dtype=np.float64)
    _need(v.shape == (spec[2]+1,), 'replicate count')
    valid = int(np.isfinite(v[1:]).sum())
    ok = bool(np.isfinite(v[0])) and valid == spec[2]
    lo, hi = np.quantile(v[1:], [.025, .975]) if ok else (None, None)
    return dict(design=layout, q_pct=q, metric=metric, unit=unit, weight=weight,
                estimate=float(v[0]) if np.isfinite(v[0]) else None,
                lo95=None if lo is None else float(lo), hi95=None if hi is None else float(hi),
                reps=spec[2], valid=valid, status='historical_only' if ok else invalid,
                seed=spec[0], branch=spec[1])


def _star(ref, d, h):
    # The ratio is formed after averaging. Zero is a possible boundary intersection.
    gain = ref - d
    valid = (gain > 0.) & (h >= 0.) & np.isfinite(gain+h)
    return np.divide(h, gain+h, out=np.full_like(gain, np.nan), where=valid)


def _mix(values, pct):
    p = pct / 100.
    return p * values['H4_D'] + (1.-p) * values['H4_H']


def _emit_pair(out, spec, layout, weight, first, strict):
    units = {'H4_D':'um', 'H4_H':'um', 'flex_H':'m/N', 'flex_D':'ratio',
             'L1_D':'fraction', 'L1_H':'fraction', 'D_H4_p95_mean_of_graphs':'um'}
    for name in first:
        delta = strict[name]-first[name]
        unit = units.get(name, 'count' if name.endswith('_count') else 'fraction')
        out.append(_row(spec, layout, '0.5-4', name, unit, weight, delta))
        if name in ('D_right_rate','D_right_count','H_write_rate','H_write_count',
                    'D_wrong_rate','D_wrong_count'):
            _need((delta <= 1.e-13).all(), 'a stricter threshold added a write')
            out.append(_row(spec, layout, '4-0.5', name, unit, weight, -delta))
    for pct in P_PCT:
        out.append(_row(spec, layout, '0.5-4', f'R_mix_p{pct:g}pct_um', 'um', weight,
                        _mix(strict,pct)-_mix(first,pct), 'missing_counterfactual_H4'))


def _graphs(work, graph_rows):
    if graph_rows is None:
        with (work/'risk_by_graph.csv').open(encoding='utf-8-sig', newline='') as f:
            graph_rows = list(csv.DictReader(f))
    by = {}
    for r in graph_rows:
        if str(r['q_pct']) == 'never':
            continue
        k = (r['design'], f"{float(r['q_pct']):g}", int(r['g']))
        _need(k not in by, 'duplicate graph row')
        by[k] = r
    full = {(l,q,g) for l in LAYOUTS for q in QS for g in range(25,55)}
    _need(set(by) == full, 'historical seven-line grid')
    result = {}
    for l in LAYOUTS:
        for q in QS:
            rows = [by[l,q,g] for g in range(25,55)]
            families = [r['family'] for r in rows]
            _need(len(set(families))==3 and
                  all(len(set(families[i:i+10]))==1 for i in (0,10,20)), 'family partition')
            def col(k):
                x = np.array([float(r[k]) for r in rows])
                _need(np.isfinite(x).all(), k)
                return x
            nH, nD = col('nH'), col('nD')
            _need(nH.sum()==nD.sum()==N and nH.min()>0 and nD.min()>0, 'graph denominators')
            x = dict(H_write_rate=col('H_write')/nH, D_right_rate=col('D_right')/nD,
                     D_wrong_rate=col('D_wrong')/nD, H4_D=col('H4_D'), H4_H=col('H4_H'),
                     L1_D=col('L1_D'), L1_H=col('L1_H'), flex_D=col('flex_D'), flex_H=col('flex_H'))
            if 'D_worse' in rows[0]:
                x['D_worse_rate'] = col('D_worse') / nD
            if 'D_H4_p95' in rows[0]:
                x['D_H4_p95_mean_of_graphs'] = col('D_H4_p95')
            result[l,q] = (col('H4_ref'), x)
    return result


def _mother(graph):
    # G25..34, 35..44, 45..54. Same bootstrap indices used in every comparison.
    offsets = np.repeat(np.array([0,10,20]),10)
    take = np.empty((MOTHER[2]+1,30),dtype=np.int64)
    take[0] = np.arange(30)
    for b in range(MOTHER[2]):
        take[b+1] = _generator(MOTHER,b).integers(0,10,30) + offsets
    out = []
    for l in LAYOUTS:
        def avg(x):
            return x[take].mean(axis=1)
        ref = avg(graph[l,'4'][0])
        stats = {}
        for q in QS:
            base, x = graph[l,q]
            _need(np.allclose(base,graph[l,'4'][0],rtol=0.,atol=1.e-12),'reference changed')
            y = {k:avg(v) for k,v in x.items() if k in ('H4_D','H4_H') or q in PRIMARY}
            stats[q] = y
            out.append(_row(MOTHER, l, q, 'pstar_vs_never', 'fraction', 'graph30',
                            _star(ref,y['H4_D'],y['H4_H']), 'no_interior_or_boundary_gain'))
            if q in PRIMARY:
                out.append(_row(MOTHER, l, q, 'R_mix_p1pct_um', 'um', 'graph30', _mix(y,1.)))
                out.append(_row(MOTHER, l, q, 'R_mix_p1pct_minus_never_um', 'um', 'graph30',
                                _mix(y,1.)-.01*ref))
        _emit_pair(out,MOTHER,l,'graph30',stats['4'],stats['0.5'])
    return out


def _cuts(score):
    # Zero-based indices into each bootstrap sample of calibration records.
    ix = np.array(RANK)-1
    values = np.empty((CAL[2]+1,2,2),dtype=np.float64)
    for rep in range(CAL[2]+1):
        col = score[:N] if rep==0 else score[_generator(CAL,rep-1).integers(0,N,N)]
        values[rep] = np.partition(col,ix,axis=0)[ix].T
    _need((values[:,:,1]>=values[:,:,0]).all(), 'reversed cut')
    return values


def _graph_weights(gs):
    g,inv,n = np.unique(gs,return_inverse=True,return_counts=True)
    _need(np.array_equal(g,np.arange(25,55)), 'test graph keys')
    return 1./(30*n[inv.ravel()])


def _suffix(score, cuts, eligible):
    # No inversion of a rounded score. Exact equality fails the strict update line.
    idx = np.flatnonzero(eligible)
    ordered = idx[np.argsort(score[idx],kind='mergesort')]
    pos = np.searchsorted(score[ordered],cuts,side='right')
    def mass(x):
        suffix = np.empty(len(ordered)+1,dtype=np.float64)
        suffix[-1]=0.
        suffix[:-1] = np.cumsum(x[ordered[::-1]],dtype=np.float64)[::-1]
        return suffix[pos]
    return mass


def _one_calibration(l, cuts, s, eligible, correct, ref, err, gh, gd, extra):
    # Errors for newly admitted rows are NOT in the original post-alarm archive.
    # Only accept a separately verified evaluator-side restoration, or mark unavailable.
    old = eligible & (s>cuts[0,0])
    missing = eligible & ~old & (s>cuts.min())
    h4 = err.copy()
    for i in np.flatnonzero(missing):
        value = extra.get((l, int(i)+N))
        if value is not None:
            _need(np.isfinite(value) and value>=0, 'invalid restored H4')
            h4[i] = value
            missing[i] = False
    H = _suffix(s[:N],cuts,eligible[:N])
    D = _suffix(s[N:],cuts,eligible[N:])
    h,d = H(gh*h4[:N]), D(gd*(h4[N:]-ref))
    e0 = float(np.sum(gd*ref))
    d += e0
    lostH = H(missing[:N].astype(float))
    lostD = D(missing[N:].astype(float))
    h[lostH>0] = np.nan
    d[lostD>0] = np.nan
    stats = dict(H_write_rate=H(gh), D_right_rate=D(gd*correct),
                 D_wrong_rate=D(gd*~correct), H4_H=h, H4_D=d)
    sample = dict(H_write_count=H(np.ones(N)),D_right_count=D(correct),
                  D_wrong_count=D(~correct))
    # Directly rescan three distinct thresholds as a check of side and prefix sums.
    for j,k in ((0,0),(0,1),(int(np.argmin(cuts[:,0])),0)):
        selected = eligible & (s>cuts[j,k])
        hm, dm = selected[:N],selected[N:]
        _need(sample['H_write_count'][j,k]==hm.sum() and
              sample['D_right_count'][j,k]==(dm&correct).sum() and
              sample['D_wrong_count'][j,k]==(dm&~correct).sum(), 'suffix counts')
        if not (missing & selected).any():
            _need(abs(h[j,k]-np.sum(gh*np.where(hm,h4[:N],0.))) < 1.e-10 and
                  abs(d[j,k]-np.sum(gd*np.where(dm,h4[N:],ref))) < 1.e-10, 'suffix H4')
    return e0, stats, sample, lostH+lostD


def _recal(root, graph, extra):
    src = root/'Phase_3/stage_2/S2-06/work'
    with np.load(src/'continuous/submission.npz',allow_pickle=False) as z:
        _need(tuple(z['designs'])==LAYOUTS, 'layouts')
        m = list(z['modes']).index('B_cont')
        scores = z['score'][:,:,m].copy()
        ids = z['ids'][N:,:,m,0].copy()
        amp = z['point'][N:,:,m].copy()
    _need(scores.shape==(N*3,2) and np.isfinite(scores).all(), 'archive scores')
    _need(np.isfinite(amp).all() and ((amp==0)|((amp>=.1-1.e-13)&(amp<=.25+1.e-13))).all(),
          'archive point')
    cuts = _cuts(scores)
    with np.load(src/'continuous/keys.npz',allow_pickle=False) as z:
        g = z['gs'][N:]
        truth = z['truth'][N*2:]
    with np.load(src/'restoration/errors.npz',allow_pickle=False) as z:
        ref = z['ref'][N:,:,m].copy()
        err = z['err'][:,:,m].copy()
    gh,gd = _graph_weights(g[:N]),_graph_weights(g[N:])
    out = []
    for i,l in enumerate(LAYOUTS):
        eligible = (ids[:,i]>=0)&(amp[:,i]>0.)
        correct = ids[N:,i]==truth
        e0, stats, counts, missing = _one_calibration(l, cuts[:,i], scores[N:,i],
                              eligible,correct,ref[:,i],err[:,i],gh,gd,extra)
        for j,q in enumerate(PRIMARY):
            base,x = graph[l,q]
            _need(abs(base.mean()-e0)<1.e-10, 'reference alignment')
            for name, v in stats.items():
                _need(abs(x[name].mean()-v[0,j])<1.e-10, 'calibration check '+l+' '+q+' '+name)
            out.append(_row(CAL,l,q,'tau','log_score','calibration',cuts[:,i,j]))
            out.append(_row(CAL,l,q,'H4_missing_if_released','count','pooled',missing[:,j]))
            out.append(_row(CAL,l,q,'pstar_vs_never','fraction','graph30',
                            _star(e0, stats['H4_D'][:,j], stats['H4_H'][:,j]),
                            'missing_H4_or_no_gain'))
            for name,v in counts.items():
                out.append(_row(CAL,l,q,name,'count','pooled',v[:,j]))
        a,b=({k:v[:,j] for k,v in stats.items()} for j in (0,1))
        _emit_pair(out,CAL,l,'graph30',a,b)
        for name,v in counts.items():
            _need((v[:,0]>=v[:,1]).all(), 'threshold nesting')
            out.append(_row(CAL,l,'4-0.5',name,'count','pooled',v[:,0]-v[:,1]))
    return out


def run(root, work, extra_h4=None, graph_rows=None):
    """Paths are pathlib.Path. Optional extras use (layout, original zero-based row)."""
    graph = _graphs(work,graph_rows)
    return {'uncertainty.csv':_mother(graph),
            'recalibration.csv':_recal(root,graph,{} if extra_h4 is None else extra_h4)}
