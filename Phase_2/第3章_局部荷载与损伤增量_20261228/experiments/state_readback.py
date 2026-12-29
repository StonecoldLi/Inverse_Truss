"""Read-only cross-check of archived arrays against separately reassembled observations.
This calculation uses plain binary arithmetic. The authoritative classifications in
pair_contrast use the higher-accuracy integer certificates, not these floating tests.
"""
from pathlib import Path
import numpy as np, argparse,csv,collections
P=Path(__file__).resolve().parents[1]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:yield from csv.DictReader(fp)
def run(root,out):
    if not __debug__:raise RuntimeError('Do not use -O')
    r=root/'results';q=r/'pair_contrast'
    terms=['tangent','total','update','trained1','trained2','trained4']
    old=collections.defaultdict(list)
    for a in read(r/'measurement/states.csv'):
        if a['pattern']=='single' and a['key'] in ('C06','WX','Gtop','Lat'):old[a['g']].append(a)
    assert len(old)==40
    counts=[]
    for g in sorted(old):
        f=q/'readings'/(g+'.npz')
        with np.load(f,allow_pickle=False) as arr:
            w={k:arr[k] for k in arr.files}
        assert w['vertical8_ref'].shape==(12,6,16) and w['xyz35_ref'].shape[:2]==(12,6)
        y=w['xyz35_ref'].reshape(12,6,2,-1)
        du=0.;dval=0.;dn=0.;dv=0.;unique=set()
        for a in old[g]:
            i=int(a['slot'])-1;m=list(w['drops']).index(float(a['level']));l=list(w['loads']).index(a['key'])
            k=int(a['sta_index'])
            assert int(a['members'])==w['members'][i] and m<5
            p=y[i,m,l]*1.e6
            true_norm=float(a['sta_norm_um']);true_loc=float(a['sta_ref_um'])
            du=max(du,abs(p[k]-true_loc))
            dn=max(dn,abs(np.linalg.norm(p)-true_norm))
            z=w['xyz35_trained'+a['step']].reshape(y.shape)[i,m,l]*1.e6
            dval=max(dval,abs(z[k]-float(a['sta_hat_um'])))
            dv=max(dv,abs(abs(z-p).max()-float(a['sta_maxerr_um'])))
            unique.add((i,m,l))
        assert len(unique)==120 and len(old[g])==360 and np.isfinite([du,dn,dval,dv]).all()
        configs=list(read(q/'pairs'/(g+'.csv')))
        for name in ['vertical8','xyz35']:
            values=[a for a in configs if a['output']==name]
            assert len(values)==342
            idx=[(np.array([int(a['slot'+tag])-1 for a in values]),
                np.array([list(w['drops']).index(float(a['d'+tag])) for a in values])) for tag in ['A','B']]
            u=w[name+'_ref'];x,y=u[idx[0]],u[idx[1]]
            z=y-x;gap=np.linalg.norm(z,axis=1)
            dif=max(abs(gap[i]*1.e6-float(a['norm_hi_um'])) for i,a in enumerate(values))
            flags=gap<=1.25e-6*np.sqrt(2.)
            assert all(c==(a['below_noise']=='1') for c,a in zip(flags,values))
            errors=0;tested=0
            for k in terms:
                v=w[name+'_'+k]
                a,b=v[idx[0]],v[idx[1]]
                norm=lambda p:np.linalg.norm(p,axis=1)
                e=(b-a)-z
                consider=np.array([t['active']=='1' for t in values])
                for test,ok,mask in [('relative',norm(e)<=gap*.02,consider),
                    ('absolute',np.max(abs(e),axis=1)<=1.e-8,None),
                    ('separate',2*np.maximum(norm(a-x),norm(b-y))<gap,None)]:
                    record=np.array([t[k+'_'+test]=='1' for t in values])
                    if mask is None:mask=np.ones(len(record),dtype=bool)
                    errors+=int(np.count_nonzero(mask & (record!=ok)));tested+=int(np.count_nonzero(mask))
            counts.append(dict(g=g,output=name,n=len(values),absolute_relative_separation_tests=tested,
                 decisions_different=errors,gap_norm_diff_um=dif,shared_reference_vectors=len(unique) if name=='xyz35' else 0,
                 archived_approximate_vectors=len(old[g]) if name=='xyz35' else 0,
                 control_component_diff_um=du if name=='xyz35' else '',
                 reference_norm_diff_um=dn if name=='xyz35' else '',
                 approximate_component_diff_um=dval if name=='xyz35' else '',
                 peak_error_diff_um=dv if name=='xyz35' else ''))
    assert len(counts)==80
    out.mkdir(parents=True,exist_ok=True)
    with (out/'两状态数组交叉核查.csv').open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.DictWriter(f,list(counts[0]));c.writeheader();c.writerows(counts)
    for k in list(counts[0])[2:]:
        v=[a[k] for a in counts if a[k]!='']
        print(k,sum(v) if 'um' not in k else max(v),flush=True)
    assert not any(a['decisions_different'] for a in counts)
    assert all(max(a[k] or 0. for k in a if k.endswith('_um'))<1.e-6 for a in counts)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--root',default=P,type=Path)
    a=cli.parse_args();run(a.root,a.out)

