"""Reconstruct results from saved row vectors. No FE solver invocation, prediction or training."""
from plan14b import HERE,ROOT,BASE,HIST,Q,FAC,SEEDS,locked,inputs,b,np,norm,sys
import csv,gzip,hashlib
from collections import defaultdict
from report14b import output

def close(x,y):
    a,c = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    assert np.allclose(a,c,atol=1e-12,rtol=1e-11),(x,y)

def zipped(name):
    with gzip.open(HERE/name,'rt',encoding='utf-8-sig',newline='') as fp:
        yield from csv.DictReader(fp)

def index(rows,*cols):
    result={}
    for r in rows:
        key=tuple(r[k] for k in cols)
        assert key not in result
        result[key]=r
    return result

def scores(row,Y,P,ij):
    errors=[]
    for q,a,c,f in zip(Q,Y,P,(1e-12,1e-6,1.)):
        assert np.isfinite(a).all() and np.isfinite(c).all() and a.shape==c.shape
        d=norm(a)
        err=norm(c-a)
        e=err/max(d,f)
        errors.append(e)
        r2=1-err**2/np.sum((a-np.mean(a))**2)
        h2=d>f and e<=.02
        for key,v in {'':e,'_norm':d,'_pred_norm':norm(c),'_abs':err,'_RMSE':err/np.sqrt(a.size),
                      '_R2':r2,'_near':int(d<=f),'_hit2':int(h2),'_hit99':int(r2>=.99),
                      '_joint':int(h2 and r2>=.99),'_cos':np.sum(a*c)/d/norm(c)}.items():
            close(row[q+key],v)
    close(row['E'],np.mean(errors))
    for h,i in enumerate(ij,1):
        close(row[f'FE_N{h}_N'],Y[1][0,i])
        close(row[f'pred_N{h}_N'],P[1][0,i])
        close(row[f'signed_N{h}_N'],P[1][0,i]-Y[1][0,i])

def verify():
    assert b.sha(HERE/'plan.json')=='1c3d6b6fb7cf209803cae1bfedf4e2587fa325398cf24bd7d9da41b3fd2d0477'
    roster=locked()
    total=index(b.rows(ROOT/'section_swap.csv'),'tag','setting','seed')
    delta=index(b.rows(HERE/'deltas.csv'),'tag','seed')
    mech=index(b.rows(HERE/'mechanics.csv'),'tag','setting')
    vis=index(b.rows(HERE/'features.csv'),'tag')
    check=index(b.rows(HERE/'increment_checks.csv'),'tag')
    selected=index(b.rows(HERE/'selection.csv'),'tag')
    critical=index(zipped('critical.csv.gz'),'tag','setting','seed','member_id')
    mem=defaultdict(list)
    for r in zipped('members.csv.gz'):
        mem[r['tag']].append(r)
    assert [len(a) for a in [total,delta,mech,vis,check,selected,critical]]==[54,27,18,9,9,9,4908]
    assert sum(map(len,mem.values()))==16304
    for item in roster:
        t=item['tag']
        x,F,ids=inputs(t)
        r=selected.pop((t,))
        members=mem.pop(t)
        assert len(members)==len(x['length_m']) and [m['id'] for m in members]==list(ids['member_ids'])
        ij=[list(ids['member_ids']).index(r['id'+h]) for h in '12']
        assert [r['id1'],r['id2']]==['1','2'] and all(x['member_role'][ij]=='upper_chord')
        assert np.ptp(x['area_m2'][ij])==0 and np.ptp(x['E_Pa'][ij])==0
        a,c=x['connectivity'].T
        axis=x['xyz_m'][c]-x['xyz_m'][a]
        length=norm(axis,axis=1)
        axis/=length[:,None]
        f,h=x['free'],x['fixed']
        def col(k):
            return np.array([float(z[k]) for z in members])
        assert set(np.flatnonzero(col('swapped')))==set(ij)
        close(col('L_m'),length)
        close(col('A0_m2'),x['area_m2'])
        close(col('E_Pa'),x['E_Pa'])
        close(col('k0_N_m'),x['E_Pa']*x['area_m2']/length)
        v=vis.pop((t,))
        j=check.pop((t,))
        assert float(v['global_max_abs'])==float(v['pool_code_max_abs'])==0
        assert int(j['changed_k'])==2 and int(j['same_length'])==(r['family']=='F1')
        assert all(float(j[k])<1e-10 for k in j if k.startswith('delta_'))
        pred=b.load(HERE/'pred'/f'{t}.npz')
        assert str(pred['plan_sha'])==b.sha(HERE/'plan.json')
        truth,ratios={},[]
        for setting,mult in [('LH',[.85,1.15]),('HL',[1.15,.85])]:
            ref=mech.pop((t,setting))
            file=HERE/ref['file']
            assert file==HERE/'fe'/f'{t}_{setting}.npz' and b.sha(file)==ref['sha256']
            z=b.load(file)
            assert str(z['plan_sha'])==str(pred['plan_sha'])
            A=x['area_m2'].copy()
            A[ij]*=mult
            for key,u in dict(**dict(x,area_m2=A),F=F,**ids).items():
                assert np.array_equal(z[key],u)
            assert b.digest(F[0])==ref['force_sha']==r['force_C06']
            assert ref['spd']==ref['factorizations']==ref['rhs']=='1'
            assert ref['k_sha']==ref['kH_sha']==b.digest(z['k']) and float(ref['max_abs_d'])==0
            k=x['E_Pa']*A/length
            ratios.append(np.mean(k))
            close(k,z['k'])
            close(col('A_'+setting+'_m2'),A)
            close(col('k_'+setting+'_N_m'),k)
            close(col('ratio_'+setting),k/k.mean())
            close(col('N_'+setting+'_N'),z['N'][0])
            close(np.mean(x['E_Pa'][ij]*A[ij]),r['nominal_EA_N'])
            close(ref['mean_EA_pair_N'],r['nominal_EA_N'])
            Y=truth[setting]=[z[q] for q in Q]
            U=np.zeros_like(F[0])
            U[f]=Y[0][0]
            U=U.reshape(-1,3)
            N=k*np.sum((U[c]-U[a])*axis,axis=1)
            internal=np.zeros_like(U)
            np.add.at(internal,a,-N[:,None]*axis)
            np.add.at(internal,c,N[:,None]*axis)
            reaction=internal.ravel()-F[0]
            assert norm(N-Y[1][0])/norm(N)<1e-10
            assert norm(reaction[f])/norm(F[0,f])<1e-10
            assert norm(reaction[h]-Y[2][0])/norm(Y[2])<1e-10 and norm(F[0,h])>0
            top=np.argsort(-abs(Y[1][0]),kind='stable')[:int(np.ceil(.05*len(k)))]
            for seed in map(str,SEEDS):
                o=total.pop((t,setting,seed))
                assert o['valid']==o['common']=='1' and o['key']=='C06' and o['force_sha']==ref['force_sha']
                assert o['pair_id']==f'{t}_{seed}' and o['k_sha']==ref['k_sha']
                assert ROOT/o['fe_file']==file and ROOT/o['pred_file']==HERE/'pred'/f'{t}.npz'
                assert [o[l] for l in ('arm','distribution','slots','state','step','index0')]==['B11','S','H+','H','20000','199']
                assert float(o['explicit_rel_max'])<1e-10
                for n,i in enumerate(ij,1):
                    close(o[f'A{n}_m2'],A[i])
                    close(o[f'k{n}_N_m'],k[i])
                    close(o[f'ratio{n}'],k[i]/k.mean())
                P=[pred[f'{setting}_{seed}_{q}'] for q in Q]
                scores(o,Y,P,ij)
                for i in top:
                    e=critical.pop((t,setting,seed,ids['member_ids'][i]))
                    close(e['signed_N'],P[1][0,i]-Y[1][0,i])
                for q in Q:
                    assert float(o[q+'_local_rel'])==float(v[q+'_local_rel'])>0
                d=delta[t,seed]
                assert d['pair_id']==o['pair_id'] and d['common']=='1' and d['contrast']=='HL-LH'
                for l in o:
                    if l.startswith('delta_'):
                        assert o[l]==('' if setting=='LH' else d[l[6:]])
        close(j['mean_k_change_rel'],ratios[1]/ratios[0]-1)
        dy=[u-w for u,w in zip(truth['HL'],truth['LH'])]
        close(col('dN_N'),dy[1][0])
        for seed in map(str,SEEDS):
            d=delta.pop((t,seed))
            dp=[pred[f'HL_{seed}_{q}']-pred[f'LH_{seed}_{q}'] for q in Q]
            scores(d,dy,dp,ij)
            assert float(d['gate_max_abs'])==float(d['global_pred_max_abs'])==0
            for i,q in enumerate(Q):
                assert int(d[q+'_same_prediction'])==0 and float(d[q+'_local_closure'])<1e-12
                close(d[q+'_FE_change_rel'],norm(dy[i])/norm(truth['LH'][i]))
                close(d[q+'_amp_ratio'],norm(dp[i])/norm(dy[i]))
    assert not any([total,delta,mech,vis,check,selected,critical,mem])
    tab=b.rows(HERE/'summary.csv')
    rec=output()
    assert len(tab)==len(rec)
    for u,v in zip(tab,rec):
        assert all(u[k]==str(y) for k,y in v.items())
    print('Verified 9 parents, 16304 members, 18 FE keys, 54 totals, 27 differences, 4908 critical rows')

def history():
    assert b.sha(HERE/'prior_manifest.csv')==HIST and b.sha(HERE/'prior_RESULTS.md')==BASE
    prior=(HERE/'prior_RESULTS.md').read_bytes()
    current=(ROOT/'RESULTS.md').read_bytes()
    assert current.startswith(prior)
    def row(blob):
        return f'RESULTS.md,{len(blob)},{hashlib.sha256(blob).hexdigest()}'.encode()
    original=(HERE/'prior_manifest.csv').read_bytes()
    assert original.count(row(prior))==1
    assert (ROOT/'manifest.csv').read_bytes()==original.replace(row(prior),row(current),1)
    return current!=prior

def archive(record):
    files=[ROOT/'RESULTS.md',ROOT/'section_swap.csv']+sorted(p for p in HERE.rglob('*') if p.is_file())
    assert not any(p.suffix in ('.part','.pyc','.tmp') for p in files)
    manifest=ROOT/'manifest_B.csv'
    if record:
        b.table(manifest,[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=b.sha(p)) for p in files])
    rows=b.rows(manifest)
    assert [r['path'] for r in rows]==[p.relative_to(ROOT).as_posix() for p in files]
    for p,r in zip(files,rows):
        data=p.read_bytes()
        if p==ROOT/'RESULTS.md':
            data=data[:int(r['bytes'])]
        assert len(data)==int(r['bytes']) and hashlib.sha256(data).hexdigest()==r['sha256']
    print('B archive SHA256 verified',len(files))

if __name__=='__main__':
    assert sys.argv[1:] in ([],['record'],['check-data'])
    verify()
    appended=history()
    if sys.argv[1:]!=['check-data']:
        assert appended
        archive(sys.argv[1:]==['record'])
