"""C/D delta checks from supplied arrays only. No file, old code or wrapper access."""
from math import fsum, hypot
import numpy as np
from scipy.spatial.distance import cdist


def run(design, G26, wx, m, groups, twins, field, scale, comp, lib0, lib1):
    issues, maxima, metrics, orbits = [], {}, [], {}
    populations = {k: [0, 0] for k in ('end_web', 'blind_U', 'drop2', 'S5')}
    totals = dict(nZ=0, lower=0, scalars=0)
    order = [25, 32, 33, 26, 27, 28, 29, 30, 31, 34]
    labels = ['C06', 'WX', 'WY', 'AY', 'skew30', 'skew45', 'skew60']

    def fail(g, key, why):
        issues.append(dict(g=int(g), key=key, error=str(why)))

    def test(g, key, x, y, unit='count', tol=0):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.shape != y.shape:
            fail(g, key, (x.shape, y.shape))
            return
        delta = np.abs(x-y)
        err = float(np.max(delta, initial=0.))
        if not np.isfinite(err) or err > tol:
            ix = np.unravel_index(int(np.argmax(delta)), delta.shape)
            fail(g, key, f'index0={ix} actual={x[ix]} expected={y[ix]} tol={tol}')
        if np.isfinite(err):
            maxima[unit] = max(maxima.get(unit, 0.), err)

    for g in order:
        try:
            d = design[g]
            xyz, ends = d['xyz_m'], d['conn0']
            free, role = d['free0'], d['member_role']
            h = m.loc[m.g == g].sort_values('member0').reset_index(drop=True)
            test(g, 'member0', h.member0, np.arange(len(ends)))
            test(g, 'ends', h[['a0','b0']], ends)
            web = role == 'web'
            corner_gap = np.minimum(xyz[:,0]-min(xyz[:,0]), max(xyz[:,0])-xyz[:,0])
            end = web & (corner_gap[ends] <= 1.e-6).any(1)
            indices = np.flatnonzero(end)
            tab = groups.loc[groups.g == g].sort_values('member1')
            test(g, 'end members', indices+1, tab.member1)
            # Full Euclidean search, reflecting both endpoints at once.
            ctr = (np.amin(xyz,0)+np.amax(xyz,0))/2
            lookup = {tuple(sorted(ends[i])): i for i in indices}
            if len(lookup) != len(indices):
                fail(g,'mirror','non-unique bar endpoints')
            reflected = []
            for key, signs in [('X1',(-1,1,1)),('Y1',(1,-1,1)),('XY1',(-1,-1,1))]:
                dist = cdist(ctr+(xyz-ctr)*signs, xyz)
                p = np.argmin(dist, axis=1)
                test(g, key+'/unique', (dist<=1.e-8).sum(1), np.ones(len(p)))
                test(g, key+'/residual', dist.min(1).max(), 0., 'xyz_m', 1.e-8)
                test(g, key+'/involution', p[p], np.arange(len(p)))
                q = np.array([lookup[tuple(sorted(pair))] for pair in p[ends[indices]]])
                test(g, key, tab[key], q+1)
                for col,tol in [('length_m',1.e-8),('area_m2',1.e-12)]:
                    y = h[col].to_numpy()
                    test(g, key+'/'+col, y[q], y[indices], col, tol)
                reflected.append(q)
                if g==26 and key=='X1':
                    xmap = p
                    test(g,'222_X1', q[indices==221]+1, [426])
            mirrors = np.column_stack([indices]+reflected)
            gid = np.min(mirrors,axis=1)+1
            test(g,'group1',tab.group1,gid)
            if (np.diff(np.sort(mirrors,axis=1),axis=1)==0).any():
                fail(g,'group1','less than four distinct bars')
            for k,col in [('end_web',None),('blind_U','blind_U'),('drop2','blind_drop2'),('S5','blind_S5')]:
                sel = np.ones(len(indices),bool) if col is None else h[col].to_numpy()[indices]
                if col:
                    test(g, k, tab[k], sel)
                    test(g, k+'/outside', int(h.loc[~end,col].sum()), 0)
                populations[k][0] += int(sel.sum())
                populations[k][1] += int(np.unique(gid[sel]).size)
            if g == 26:
                # Recover the archived physical response with zeros on constrained rows.
                v = np.zeros((2, xyz.size))
                v[:,free] = G26[[221,425]] * .001
                va, vb = v.reshape(2,-1,3)
                residual = vb - va[xmap]*[-1.,1.,1.]
                ref = float(abs(vb).max())
                shift = float(np.mean(residual[:,0]))
                args = dict(x_rel=float(abs(residual[:,0]).max()/ref),
                            x_centered_rel=float(abs(residual[:,0]-shift).max()/ref),
                            yz_rel=float(abs(residual[:,1:]).max()/ref))
                ff = field.iloc[0]
                test(g,'field IDs',[ff.g,ff.member1_a,ff.member1_b],[26,222,426])
                if len(field)!=1 or ff.mirror!='X':
                    fail(g,'field','wrong count or reflection')
                for key, val in args.items():
                    test(g,key,val,ff[key],'relative_field',1.e-10)
                test(g,'x_shift',shift,ff.x_shift_m_N,'shift_m_N',1.e-18)
                test(g,'centered residual',max(args['x_centered_rel'],args['yz_rel']),0.,'rigid_rel',1.e-8)
                proj = v[:,free] @ d['F_N'][:,[0,1,3]]
                shares = proj[:,1]**2 / (proj[:,:2]**2).sum(1)
                units = np.linalg.norm(v,axis=1)
                fac = 1.e6*d['U_m_per_N'][[221,425]] / units
                amp = fac[:,None] * abs(proj)
                z_rms = amp[:,2]*np.linalg.norm(v[:,2::3],axis=1)/units/np.sqrt(len(d['z_order0']))
                rows = twins.sort_values('member1')
                test(g,'twins',rows.member1,[222,426])
                test(g,'WX_D2_share',shares,rows.WX_D2_share,'ratio',1.e-10)
                test(g,'R_C06_WX_AY',amp,rows[['R_C06_um','R_WX_um','R_AY_um']],'R_um',1.e-6)
                test(g,'Zrms_AY_um',z_rms,rows.Zrms_AY_um,'Z_um',1.e-6)
                orbits.update(args,WX_D2_shares=shares.tolist(),AY_Z_um=z_rms.tolist())
        except Exception as ex:
            fail(g,'C',repr(ex))
            continue
        try:
            if list(d['load_id'])!=labels:
                fail(g,'load_id','different design columns')
            # Sum in global node order, retaining a separate array of constrained loads.
            orig = np.asarray(wx[g],float).reshape(-1,3)
            fixed = orig.copy()
            fixed.flat[free] = 0.
            x = orig-fixed
            y = np.zeros_like(x)
            y.flat[free] = d['F_N'][:,2]
            test(g,'WX_free',orig.ravel()[free],d['F_N'][:,1],'force_N',1.e-6)
            nx,ny = np.linalg.norm(x),np.linalg.norm(y)
            test(g,'same L2',nx,ny,'force_N',1.e-6)
            u = [fsum(t) for t in x.T]
            v = [fsum(t) for t in y.T]
            ratio = hypot(*v[:2])/hypot(*u[:2])
            vals = dict(WX_norm_N=nx,WY_norm_N=ny,WX_y_norm_N=np.linalg.norm(x[:,1]),
                        angle_WX_WY_deg=np.degrees(np.arccos((x*y).sum()/nx/ny)),
                        horizontal_ratio=ratio,web=int(web.sum()),end_web=int(end.sum()))
            cc = comp[comp.g==g].iloc[0]
            for j,axis in enumerate('xyz'):
                vals['WX_'+axis+'_N']=u[j]
                vals['WY_'+axis+'_N']=v[j]
                for name,vec in [('full',orig),('fixed',fixed)]:
                    key = 'WX_'+name+'_'+axis+'_N'
                    test(g,key,fsum(vec[:,j]),cc[key],'force_N',1.e-6)
            for key in ('w_primary','w_mech'):
                w = d[key]
                for kind in np.unique(role):
                    ids = role==kind
                    basis = d['U_m_per_N'][ids] if key=='w_mech' else np.ones(ids.sum())
                    if basis.sum()==0:
                        basis = np.ones(ids.sum())
                    test(g,key+'/'+kind,w[ids],basis/(30*fsum(basis)),'weight',1.e-10)
                    test(g,key+'/mass/'+kind,fsum(w[ids]),1./30,'weight',1.e-10)
                vals[key+'_web_pct']=100*fsum(w[end])/fsum(w[web])
                vals[key+'_all_pct']=100*fsum(w[end])/fsum(w)
            nz = int((free%3==2).sum())
            nlow = int((role=='lower_chord').sum())
            test(g,'z_order0',np.sort(d['z_order0']),np.flatnonzero(free%3==2))
            test(g,'lower1',d['lower1'],np.flatnonzero(role=='lower_chord')+1)
            budget = 12*((35*nz+99)//100)
            ss = scale[scale.g==g].iloc[0]
            test(g,'equal_horizontal',ss.equal_horizontal_multiplier,1/ratio,'ratio',1.e-10)
            for lib in (lib0,lib1):
                item = next(item for item in lib['graphs'] if item['g']==g)
                test(g,'budget',[item[k] for k in ('nZ','max_scalars','max_stations_XYZ_3L',
                    'unused_scalars_XYZ_3L','same_sites_XYZ_3L')],[nz,budget,budget//18,budget%18,18*(budget//12)])
            for key,val in vals.items():
                unit,tol = ('force_N',1.e-6) if key.endswith('_N') else ('ratio',1.e-10)
                test(g,'scale/'+key,ss[key],val,unit,tol)
                test(g,'index/'+key,item['nominal_scale'][key],val,unit,tol)
            totals['nZ']+=nz
            totals['lower']+=nlow
            totals['scalars']+=budget
            metrics.append(vals)
        except Exception as ex:
            fail(g,'D',repr(ex))
    for frame,name,columns in [(scale,'scale',['g']),(comp,'components',['g']),(groups,'groups',['g','member1'])]:
        if frame.duplicated(columns).any() or set(frame.g)!=set(order):
            fail(0,name,'duplicate keys or unexpected graph set')
    for key,expected in [('end_web',[500,125]),('blind_U',[99,34]),('drop2',[47,20]),('S5',[3,2])]:
        test(0,key,populations[key],expected)
    orbits['members_and_groups']=populations
    if len(metrics)==10:
        def mean(key):return fsum(float(row[key]) for row in metrics)/10
        ratios=[row['horizontal_ratio'] for row in metrics]
        v=dict(horizontal_ratio_min=min(ratios),horizontal_ratio_max=max(ratios),
               primary_pct_of_web=mean('w_primary_web_pct'),mech_pct_of_web=mean('w_mech_web_pct'),
               primary_pct_of_all=mean('w_primary_all_pct'),mech_pct_of_all=mean('w_mech_all_pct'))
        v['ratio']=v['mech_pct_of_web']/v['primary_pct_of_web']
        for key,val in v.items():
            test(0,'summary/'+key,lib1['nominal_summary'][key],val,'ratio',1.e-10)
        test(0,'budget totals',list(totals.values()),[4484,4244,18900])
        totals.update(v)
    return dict(C=orbits,D=totals,max_abs_diff=maxima),issues
