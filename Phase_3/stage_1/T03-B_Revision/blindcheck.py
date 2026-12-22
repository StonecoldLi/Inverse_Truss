"""Export four minimal cases and compare the standalone implementation against all 2,160 held development decisions."""
from driver import *
from core import *
from learner import weights
from collections import defaultdict
import importlib.util,subprocess
P=Path('demo')
def save(p,u):
    b=io.BytesIO()
    np.savez(b,**u);put(p,b.getvalue())
def stand():
    spec=importlib.util.spec_from_file_location('reader',P/'diagnose.py')
    a=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    return a
def prepare(x):
    return dict(T=x['T'],member_ids=x['member_ids'],rho=x['rho'],sigma=x['sigma'],pick=x['pick'],loads=np.array(['C06','W+X']),unit=np.array('mm'),axis=np.array('Z'))
def line(v,j):
    return {k:r[j:j+1] for k,r in v.items()}
def policy(g,noise,cuts,W,sc):
    f=int(split[g]['fold'])
    return dict(load_order=['C06','W+X'],scale='sqrt(2) times single reading sigma',sigma_mm=sc.tolist(),
                cuts={n:cuts[noise,f,n] for n in names},w={str(s):W[s,f].tolist() for s in cfg['seeds']},
                scope='Frozen development comparison. No clearance or deployment risk estimate.')
names=['A0','P10','U3','M3','R3_11','R3_29','R3_47']
def name(r):return r['method']+('_'+r['seed'] if r['seed']!='0' else '')
def main():
    receipt=obj('evaluation/receipt.json')
    assert sha('evaluation/cases.csv')==receipt['outputs']['cases'] and sha('evaluation/thresholds.csv')==receipt['outputs']['thresholds']
    W,_=weights();a=stand()
    cuts={}
    for path in ('evaluation/thresholds.csv',pin_b('eval/thresholds.csv')):
        for r in read(path):
            if r['pool']=='dev' and name(r) in names:
                cuts[r['noise'],int(r['eval_fold']),name(r)]=float(r['cut'])
    assert len(cuts)==42
    records=defaultdict(dict)
    for path in ('evaluation/cases.csv',pin_b('eval/cases.csv')):
        for r in read(path):
            if name(r) not in names or r['pool']!='dev':continue
            records[r['g'],int(r['row'])][name(r)]=r
    assert len(records)==2400
    examples={('25',6):'sample01',('25',12):'sample02',('41',18):'sample03',('45',65):'sample04'}
    tests=[];exports=[];counts=0;rejects=0;maxd=0.;times=[]
    for g,s in split.items():
        if s['role']!='dev':continue
        x=graph(g);v=load_y(g,x);tx=prepare(x);peak=0.;n=0
        for j in sorted(q for h,q in records if h==g):
            gold=records[g,j];assert len(gold)==len(names)
            noise=gold['A0']['noise'];y=line(v,j);policy0=policy(g,noise,cuts,W,y['sigma_mm'][0])
            example=(g,j) in examples
            if not example and gold['A0']['scope']=='pair':continue
            if example:
                dest=P/examples[g,j]
                save(dest/'observation.npz',y);save(dest/'nominal.npz',tx)
                policy0.update(template_sha256=sha(dest/'nominal.npz'))
                dump(dest/'policy.json',policy0)
                tx0,y0,policy0=a.pack(dest)
                assert all(np.array_equal(y0[k],y[k]) for k in y)
                assert all(np.array_equal(tx0[k],tx[k]) for k in tx)
            tic=clock()
            result=a.diagnose(tx,y,policy0,True)
            ms=duration(tic)
            times.append(ms)
            if n==0:
                for extra in ('baseline','target','D0','truth','S_half'):
                    try:a.diagnose(tx,{**y,extra:1},policy0)
                    except ValueError:rejects+=1
                    else:raise AssertionError(extra)
                for k,v0 in [('delta_mm',np.repeat(y['delta_mm'],2,axis=0)),('valid',~y['valid']),('sigma_mm',y['sigma_mm']*10)]:
                    try:a.diagnose(tx,{**y,k:v0},policy0)
                    except ValueError:rejects+=1
                    else:raise AssertionError(k)
            if example:
                dump(dest/'example_output.json',result)
                check=subprocess.run([sys.executable,'-I','-B','diagnose.py',dest.name],cwd=P,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True,
                                     creationflags=subprocess.CREATE_NO_WINDOW,timeout=60)
                assert json.loads(check.stdout)==result
                exports.append(dict(directory=dest.name,g=g,row=j,noise=noise,return_code=check.returncode,
                    nominal=sha(dest/'nominal.npz'),observation=sha(dest/'observation.npz'),policy=sha(dest/'policy.json'),
                    output=sha(dest/'example_output.json')))
            for m,k in result['methods'].items():
                ref=gold[m]
                assert k['alarm']==bool(int(ref['alarm'])) and k['refusal']==bool(int(ref['refusal'])),(g,j,m)
                key=ref['first'] if int(ref['issued']) else None
                top=set(ref['top'].split('|')) if k['alarm'] and ref['top'] and not k['refusal'] else set()
                assert key==k['unique_member'] and set(k['list_issued'])==top,(g,j,m,k,ref)
                if key is not None:maxd=max(maxd,abs(float(ref['rate'])-k['estimate']))
                peak=max(peak,abs(float(ref['score'])-k['score']))
                if m in ('U3','M3','A0'):
                    assert abs(k['posterior_damage_H0_vs_full_single']-float(ref['prob']))<1e-7
                n+=1
        assert peak<1e-7 and maxd<1e-7
        counts+=n;tests.append(dict(g=g,compared=n,max_score_abs=peak))
    assert counts==(2160+1)*7 and rejects==240 and len(exports)==4
    table('checks/demo.csv',tests);table('checks/demo_commands.csv',exports)
    out=dict(cases=counts//7,compared=counts,examples=len(exports),rejected=rejects,amplitude_delta=maxd,
            max_score_delta=max(q['max_score_abs'] for q in tests),median_all_seven_ms=np.median(times),p95_all_seven_ms=np.quantile(times,.95),
            code=code('demo/diagnose.py blindcheck.py core.py evaluation/receipt.json checks/demo.csv checks/demo_commands.csv'))
    dump('checks/demo.json',out)
    print(out)
    return out
