"""03.3 coefficient-only B1. Check source material and all forces before using targets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine03 import *
from fit03 import guard
P=Path('coeff_control')
p0='a8e15c4a0062423a910019fe6bf8d12bda39f202fa338462070b417fa0108d80'
winds=keys[2:6]
assert winds==['W+X','W-X','W+Y','W-Y']
spec=[(f'HC_{w}_{c}',w,c/100) for w,c in product(winds,(51,54,58))]
hc=keys[:38]+[r[0] for r in spec]
assert len(set(hc))==50
def mix(v):
    return np.stack([v[0]+a*v[keys.index(w)] for _,w,a in spec])

def prior():
    assert sha(P/'p0_manifest.csv')==p0
    items=rows(P/'p0_manifest.csv')
    assert len(items)==491
    for r in items:
        f=P/'p0_RESULTS.md' if r['path']=='RESULTS.md' else Path(r['path'])
        assert sha(f)==r['sha256'],f
    assert (R/'RESULTS.md').read_bytes().startswith((R/P/'p0_RESULTS.md').read_bytes())
    b=read('bounds_gate.json');p=Path(b['source'])
    assert guard()==20000 and b['h']==4 and sha(p)==b['csv'] and sha(p.with_suffix('.py'))==b['script']
    assert sum(int(r['actual']) for r in rows('far_bounds.csv'))==150
    assert read('preflight.json')['go'] and sha(OLD/'plan.json')==read('preflight.json')['plan_sha']
    for path,d in read(OLD/'plan.json')['code'].items():assert sha(OLD/path)==d
    assert sha(S/'02/evidence.sha256')==read('validation.json')['view_sha']
    assert len(tr)==130 and len(sel)==18 and len(dv)==30 and not set(tr)&set(dv)
    assert all(list(select.keys(t))==templates+inner for t in sel)
    assert all(list(dev.keys(t))==evalkeys for t in dv)
    assert len(rows('learning.csv'))==2400 and len(rows('runs.csv'))==12
    assert read('pair_status.json')['gate']=='complete' and read('D.json')['fixed_intersection']==4500
    assert {(r['arm'],int(r['seed']),int(r['fixed'])) for r in rows('runs.csv')}==set(product(A,seeds,[20000]))
    old={r['group']:float(r['delta_pp']) for r in rows('paired_effects.csv') if r['contrast']=='B10-B11'
        and r['scope']=='ID' and r['q']=='E' and r['seed']=='mean' and r['group'] in ('inner','inner_S','inner_W','template','Cprime')}
    assert abs(old['inner']-(old['inner_S']+old['inner_W'])/2)<1e-10
    cols=rows(OLD.parent/'02/coefficients.csv')
    assert [r['case'] for r in cols]==templates
    common=np.vstack([np.eye(8),np.array([[float(r[k]) for k in basic] for r in cols])])
    extra=mix(np.eye(8))
    assert len(np.unique(np.vstack([common,extra]),axis=0))==49
    reserved=[r for r in rows(S/'02/load_plan.csv') if r['kind']=='coeff']
    assert {(r['part'],r['wind'],float(r['coef'])) for r in reserved}=={(p,w,a) for p,a in [('dev',.52),('test',.55)] for w in winds}
    assert not {float(r['coef']) for r in reserved}&{a for _,w,a in spec}
    dump(P/'trigger.json',dict(p0_manifest=p0,original_four_complete=True,old_B10_minus_B11_pp=old,
         ambiguity='H adds 12 repeat draws, H+ adds 12 spatial keys. Separate coefficient-only keys at fixed B1.',
         arm='B1C',seeds=seeds,replaced=spec,step=20000,batch=16,selection=read('budget.json')['selection'],
         contrasts=['B10-B1C','B1C-B11','B10-B11'],baseline='paired, diagnostic only, no change to D',
         eval='18 ID primary and template, Cprime and other dev strata descriptive only, 12 large separate',
         reserved_coefficients=[.52,.55],original_bounds=b['bounds'],budget=sha('budget.json'),old_D=sha('D.json')))
    table(P/'arms.csv',[r for r in rows('arms.csv') if r['arm'] in ['B10','B11']]+[dict(rows('arms.csv')[-1],arm='B1C',library='HC')])

def space(v):
    v=v.T; d=norm(v,axis=0)
    assert min(d)>1e-6
    u,s,_=np.linalg.svd(v/d,full_matrices=False)
    return u[:,s>s[0]*1e-10*max(v.shape)]
def distances(f,added):
    # Compare original slots and all 12 new vectors. Never subtract two near-equal squares.
    z=np.vstack([f,added]);names=keys+hc[38:]
    d=norm(z,axis=1);assert min(d)>1e-6
    def rel(i):
        a=norm(z-z[i],axis=1)/np.maximum(1.,np.maximum(d,d[i]));a[i]=np.inf
        return a
    same=[(i,j) for i in range(38) for j in np.flatnonzero(rel(i)[:i]<=1e-8)]
    assert same==[(8,0)],same
    ans=[]
    for i in range(50,62):
        a=rel(i);ix=list(range(38))+list(range(50,62))
        j=ix[np.argmin(a[ix])]
        ans.append((names[j],a[j],min(a[38:50])))
    return ans

def inspect():
    audit=[];geoms=[];slots=[]
    for t in tr:
        assert list(train.keys(t))==keys
        x=train.inputs(t);F=x['F'];extra=mix(F);free=x['free'];v=F[:,free];u=extra[:,free]
        full=distances(F,extra);masked=distances(v,u)
        base=space(v[:8]);ranks=[space(a).shape[1] for a in [v[:38],np.vstack([v[:38],u]),v]]
        eta=norm(u-u@base@base.T,axis=1)/norm(u,axis=1)
        assert ranks[0]==ranks[1] and ranks[0]==base.shape[1] and max(eta)<1e-8,(t,ranks,max(eta))
        rec=rows('slots/'+t+'.csv');k=digest(x['E_Pa']*x['area_m2']/x['length_m'])
        assert len(rec)==50
        for i,r in enumerate(rec):
            assert r['tag']==t and int(r['slot'])==i and r['key']==keys[i] and r['state']=='H'
            assert r['stiffness_sha']==k and r['force_sha']==digest(F[i])
            slots.append(dict(r,key=hc[i],force_sha=digest(extra[i-38]) if i>=38 else r['force_sha'],
                replaced=int(i>=38),B11_key=keys[i]))
        for j,(label,w,a) in enumerate(spec):
            h,b,c=full[j];g,d,e=masked[j]
            audit.append(dict(tag=t,slot=j+38,key=label,wind=w,alpha=a,near_full=h,gap_full=b,near_free=g,gap_free=d,
                 gap_B11_extra_full=c,gap_B11_extra_free=e,free_N=norm(u[j]),eta_old8=eta[j],
                 duplicate=int(min(b,c,d,e)<=1e-8)))
        geoms.append(dict(tag=t,alias='D=C01',old8_rank=base.shape[1],B10_rank=ranks[0],B1C_rank=ranks[1],
                         B11_rank=ranks[2],old_unique_forces=37,HC_unique_forces=49))
    table(P/'duplicates.csv',audit);table(P/'ranks.csv',geoms)
    assert len(audit)==1560 and not any(r['duplicate'] for r in audit)
    table(P/'slots.csv',slots)
    print('forces passed',len(audit),min(r['gap_free'] for r in audit),max(r['eta_old8'] for r in audit),Counter((r['B1C_rank'],r['B11_rank']) for r in geoms))
if __name__=='__main__':
    prior()
    inspect()
    dump(P/'force_gate.json',dict(n=1560,duplicate=0,epsilon=1e-8,slots=sha(P/'slots.csv'),audit=sha(P/'duplicates.csv'),trigger=sha(P/'trigger.json')))

