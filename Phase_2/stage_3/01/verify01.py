"""Read-only verification of output keys, lower bounds and restart provenance.
Check two geometries using QR least squares and the bar-end recovery path."""
from fields import *
from scipy.linalg import lstsq
import zipfile

def check_archive():
    """Check the delivered files and compare scientific outputs to the pre-review record."""
    current=index(rows(OUT/'manifest.csv'),lambda r:r['path'])
    for name,r in current.items():
        p=(OUT/name).resolve()
        assert p.is_relative_to(OUT) and p.is_file(),name
        assert p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],name
    snapshot='pre_review_20261217.zip'
    with zipfile.ZipFile(OUT/snapshot) as z:
        original=index(csv.DictReader(io.StringIO(z.read('manifest.csv').decode('utf-8-sig'))),
                       lambda r:r['path'])
        assert set(current)==set(original)|{snapshot}
        for name,r in original.items():
            if name in z.namelist():
                assert hashlib.sha256(z.read(name)).hexdigest()==r['sha256'],name
            else:
                assert current[name]==r,name
        data=[name for name in original if Path(name).suffix in ('.csv','.npz')]
        assert all(current[name]==original[name] for name in data)
    print('Verified manifest files:',len(current),'unchanged result tables and arrays:',len(data))

def qr(a,b):
    return lstsq(a,b,cond=1e-12,lapack_driver='gelsy')[0]
def vals(rs,key):return np.array([float(r[key]) for r in rs])
def check_reaction(summary):
    """Detect wrong reaction offsets and denominators with a nonzero constraint load."""
    tag='dev_C1_S3_01'
    x,_,G,F,Y=data(tag)
    i=o.H.index('H__reconstructed_combo__C07')
    R=Y[2][i]
    T=R+F[i,x['fixed']]
    phi=G['T']
    residual=lambda y:norm(phi@qr(phi,y)-y)
    d=max(norm(R),o.FLOOR[2])
    correct=residual(T)/d
    wrong=[residual(R)/d,residual(T)/max(norm(T),o.FLOOR[2])]
    close(correct,float(summary['0a',tag,'combo','C07']['R']))
    assert all(abs(v-correct)>1e-9 for v in wrong)
    print('C07 relative R errors (correct / omitted offset / shifted norm):',correct,*wrong)

def check_bounds(summary,actual):
    """Check each model against the objective it minimizes on the same keys."""
    lower_e=templates=breaches=0
    for r in actual:
        a=r['arm']
        ref=summary[a,r['tag'],r['group'],r['load']]
        if a=='0a':
            assert all(float(r[q])+1e-9>=float(ref[q]) for q in codes)
        else:
            # A shared displacement vector minimizes joint MS, not arithmetic mean E.
            channel_errors=[float(r[q]) for q in codes]
            ms=np.mean(np.square(channel_errors))
            close(ms,float(r['MS']))
            close(np.mean(channel_errors),float(r['E']))
            below=ms+1e-9<float(ref['MS'])
            if r['group']=='combo':
                templates+=1
                lower_e+=int(float(r['E'])+1e-9<float(ref['E']))
                breaches+=int(below)
            else:
                assert not below,(r['tag'],r['load'],r['seed'])
    print('0b templates with smaller E than the joint fit:',lower_e,'/',templates,'MS breaches:',breaches)
    assert breaches==0

    budget=index(rows(OUT/'budget_steps.csv'),lambda r:(int(r['seed']),r['mode']+r['cap']))
    steps={k:int(v['step']) for k,v in budget.items()}
    assert set(steps)==set(product(seeds,['fixed10000','fixed20000','best10000','best20000']))
    endpoints=rows(OUT/'endpoint_fields.csv')
    by_key=index(endpoints,lambda r:((int(r['seed']),r['method']),r['tag'],r['load']))
    assert set(by_key)==set(product(steps,select,o.C))
    unique={}
    for ((seed,mode),t,l),r in by_key.items():
        step=steps[seed,mode]
        assert r['arm']=='0a' and r['group']=='combo' and int(r['step'])==step
        ref=summary['0a',t,'combo',l]
        assert r['parent']==ref['parent']
        assert all(float(r[q])+1e-9>=float(ref[q]) for q in codes)
        # Fixed and best can name exactly the same weights.
        errors=tuple(r[q] for q in 'uNRE')
        assert unique.setdefault((seed,step,t,l),errors)==errors
    floor=np.mean([float(summary['0a',t,'combo',l]['N']) for t,l in product(select,o.C)])
    print('A3 records / unique seed-step keys / graph-load keys:',len(endpoints),len(unique),len(select)*len(o.C))
    print('Matched select18 A1 mean N:',floor)

def check():
    proj=rows(OUT/'projection.csv')
    rk=rows(OUT/'rank.csv')
    key=lambda r:(r['arm'],r['tag'],r['group'],r['load'])
    expect={(a,t,g,l) for a,t in product(['0a','0b'],dev) for g,L in [('basis',o.B),('combo',o.C)] for l in L}
    summary=index(proj,key)
    assert set(summary)==expect
    check_reaction(summary)
    actual=rows(OUT/'actual.csv')
    assert set(index(actual,lambda r:(key(r),int(r['seed']))))==set(product(expect,seeds))
    check_bounds(summary,actual)
    for r in proj:
        close(np.mean([float(r[q])**2 for q in codes]),float(r['MS']))
        assert float(r['actual_MS'])>=float(r['MS'])-1e-10
        for q in (['joint'] if r['arm']=='0b' else codes):
            assert len({r[f'rank_{q}_{c:.0e}'] for c in cuts})==1
        for q in codes:close([float(r[f'{q}_{c:.0e}']) for c in cuts],float(r[q]))
    rt=index(rk,lambda r:(r['tag'],r['group'],r['channel'],float(r['tol'])))
    nodes=rows(OUT/'point_keys.csv')
    selected={r['tag'] for r in nodes}
    assert set((t.split('_')[1],t.split('_')[2]) for t in selected)==set(product(['F1','C1','C2'],['S1','S3','S5']))
    assert selected<=set(dev) and len(selected)==9 and len(nodes)==216
    assert set(rt)==set(product(selected,['basis','combo','point'],codes,cuts))
    detail=index(rows(OUT/'a2_fields.csv'),lambda r:(r['tag'],r['group'],r['method'],r['seed'],r['load']))
    count=0
    for t in sorted(selected):
        x,k,G,F,Y=data(t)
        with np.load(OUT/'points'/f'{t}.npz') as z:
            pk=sorted([r for r in nodes if r['tag']==t],key=lambda r:int(r['row0']))
            top=np.unique(x['connectivity'][x['member_role']=='upper_chord'])
            assert len(set(z['node_id']))==len(pk)==24
            f=np.zeros((24,x['xyz_m'].size))
            for i,r in enumerate(pk):
                j=int(r['node0'])
                assert j in top and x['node_ids'][j]==r['node_id']==z['node_id'][i]
                assert r['load']==z['load'][i] and 3*j+2==x['free'][int(r['free_col0'])]
                assert r['sha256']==sha(OUT/r['file'])
                f[i,3*j+2]=-1000.
            assert np.array_equal(f[:,x['free']],z['Ffree_N'])
            assert np.array_equal(z['free_dof'],x['free'])
            py=[z[q] for q in ('u_m','N_N','R_N')]
            assert max(verify_truth(x,k,f,py))<1e-9
        for g,ff,yy,L in [('combo',F[8:],[p[8:] for p in Y],o.C),('basis',F[:8],[p[:8] for p in Y],o.B),('point',f,py,[r['load'] for r in pk])]:
            for j,q in enumerate(codes):
                r=rt[t,g,q,1e-12]
                for cut in cuts:
                    alt=rt[t,g,q,cut]
                    for field in ('rank_F','rank_PF','rank_FD','rank_Z','rank_phi','A1_MS','encoding_MS','A2_MS'):
                        close(float(alt[field]),float(r[field]))
                ref=[('A1','','A1_MS'),('A2','','A2_MS')]+[('0aH',str(s),f'actual_MS_{s}') for s in seeds]
                for method,s,field in ref:
                    a=[detail[t,g,method,s,l] for l in L]
                    close(np.mean(vals(a,q)**2),float(r[field]))
                    count+=len(L)
                if t not in ['dev_F1_S1_01','dev_C2_S5_01']:continue
                # Explicit shared linear map, not a left/right SVD projector.
                phi=bases(G)[j]
                target=yy[j].T.copy()
                if q=='R':target+=ff[:,x['fixed']].T
                D=np.maximum(norm(yy[j],axis=1),o.FLOOR[j])
                obs=target/D
                Z=o.code(G,ff)/D[:,None]
                coeff=qr(phi,obs)
                estimate=phi@qr(Z,coeff.T).T@Z.T
                close(np.sum((obs-estimate)**2)/len(L),float(r['A2_MS']),1e-9)
                close(np.sum((obs-phi@coeff)**2)/len(L),float(r['A1_MS']),1e-9)
        if t not in ['dev_F1_S1_01','dev_C2_S5_01']:continue
        # Obtain the 54 response columns from force-free bar-end recovery.
        fields=o.recover(x,k,np.zeros((54,F.shape[1])),G['U'].T)[0]
        with np.load(OUT/'joint'/f'{t}.npz') as z:
            assert list(z['loads'])==o.H and z['coeff'].shape==(38,54)
            for i,l in enumerate(o.H):
                d=[max(norm(y[i]),floor) for y,floor in zip(Y,o.FLOOR)]
                a=np.vstack([p.T/scale for p,scale in zip(fields,d)])
                target=np.r_[Y[0][i]/d[0],Y[1][i]/d[1],(Y[2][i]+F[i,x['fixed']])/d[2]]
                fit=qr(a,target)
                close(a@fit,a@z['coeff'][i],1e-9)
                entry=summary['0b',t,'basis' if i<8 else 'combo',l.split('__')[-1]]
                close(norm(a@fit-target)**2/3,float(entry['MS']),1e-9)
    assert count==9*62*3*5
    balance=rows(OUT/'balance.csv')
    assert set(index(balance,lambda r:(r['tag'],int(r['seed']))))==set(product(selected,seeds))
    for r in balance:
        assert int(r['rank_Ku'])<=int(r['rankPF'])<=11 and float(r['measured_squared_ratio'])>=13/24
    curves=rows(OUT/'continuation.csv')
    restart=index(rows(OUT/'restart.csv'),lambda r:int(r['seed']))
    for s in seeds:
        r=restart[s]
        p=OUT/f'continuation/{s}.npz'
        assert sha(p)==r['extended_sha']
        with np.load(p) as z:
            H=z['orders']
            assert int(z['step'])==20000 and H.shape==(20000,16)
            assert np.array_equal(H[:10000],np.load(file03(f'orders/130_{s}.npy'))[0])
            assert np.all(H%50<38) and set(np.unique(H//50))==set(view['130'])
            assert hashlib.sha256(H[10000:].tobytes()).hexdigest()==r['suffix_sha']
        sub=[v for v in curves if int(v['seed'])==s]
        assert [int(v['step']) for v in sub]==list(range(100,20001,100))
        for v in sub: close(float(v['E']),np.mean([float(v[q]) for q in codes]))
        es=vals(sub,'E')
        best=np.minimum.accumulate(es)
        assert np.array_equal(best,vals(sub,'best_E'))
        stops=[(i+1)*100 for i in range(10,len(es)) if best[i]>=best[i-10]]
        assert int(sub[-1]['first_stop'])==min(stops)
        print('seed',s,'10k / 20k',es[99],es[-1],'first hypothetical stop',stops[0])
    print('Verified all planned keys and 8370 channel errors, QR checks on 76 joint and 18 shared fits.')
if __name__=='__main__':
    if '--archive' in sys.argv:check_archive()
    check()
