"""Closing study: development-only comparison of fixed-load and load-coupled static increments.
No training, no split changes, no use of the exam. Launches MAPDL only with --execute.
Run with Python -B, truss environment. See protocol.md.
"""
from pathlib import Path
import sys, os, csv, json, contextlib, hashlib, subprocess, time, argparse
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from numpy.linalg import norm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
OUT=Path(__file__).resolve().parent
P2=OUT.parents[1]
sys.path[:0]=[str(P2.parent),str(P2/'stage_2/02')]
from Phase_2.src.p2_apdl import apdl, runner
from learning.reader import Library,guard
guard()
dev=Library('dev')
assert __debug__
target='dev_C1_S3_01'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
selected=sorted([v['tag'] for v in read(P2/'stage_3/01/section_B/selection.csv')])
assert len(set(selected))==9 and set(selected)=={f'dev_{x}_S{j}_01' for x in ('C1','C2','F1') for j in (1,3,5)}
def writecsv(p,items):
    assert items
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for a in iter(lambda:f.read(1024*1024),b''):h.update(a)
    return h.hexdigest()
def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item()),encoding='utf-8')
def rel(x,y,eps=1e-15):
    return float(norm(x-y)/max(norm(y),eps))
def geom(x):
    edges=x['connectivity'];p=x['xyz_m']
    v=p[edges[:,1]]-p[edges[:,0]]
    L=norm(v,axis=1)
    assert np.allclose(x['length_m'],L,rtol=1e-13,atol=1.e-14)
    e=v/L[:,None]
    indices=(3*edges[:,:,None]+np.arange(3)[None,None,:]).reshape(len(L),6)
    B=coo_matrix((np.hstack((-e,e)).ravel(),(np.repeat(np.arange(len(L)),6),indices.ravel())),shape=(len(L),p.size)).tocsr()
    return L,B
def solve(model,B,L,F):
    f,c=model['free'],model['fixed']
    k=model['E']*model['A']/L
    bf=B[:,f]
    K=(bf.T@bf.multiply(k[:,None])).tocsc()
    lu=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
    u=lu.solve(F[f]);N=(bf@u)*k;g=B.T@N
    assert rel(g[f],F[f])<1e-9
    return {'u':u,'N':N,'R':g[c]-F[c]},lu
suffix={'C06':'__direct_combo__C06','WX':'__basis__W+X'}
def getF(x,kind):
    if kind in suffix:return x['H'+suffix[kind]+'_F'].ravel().copy()
    assert kind=='P54'
    F=np.zeros(x['xyz_m'].size);i,=np.where(x['node_ids']=='54')[0]
    F[3*i+2]=-1000.
    return F
def design(t,x):
    assert t in selected
    specs=[('H','H',-1,0.,['C06','WX']+(['P54'] if t==target else []))]
    for j in '123':
        a=dev.items[t]['states']['M'+j];b=dev.items[t]['states']['G'+j]
        assert a['d']==b['d'] and a['members']==b['members']
        idx,=np.where(x['member_ids']==a['members'][0])[0]
        assert x['member_role'][idx]==('upper_chord','lower_chord','web')[int(j)-1]
        for me in 'MAG':
            keys=['C06'] if me=='A' else ['C06','WX']
            if me=='G' and t==target and j=='3':keys+=['P54']
            specs.append((me+j,me,idx,a['d'],keys))
    if t==target:
        assert specs[-1][0]=='G3' and x['member_ids'][specs[-1][2]]=='1035'
        for d in (.05,.25):
            specs.append(('G'+str(int(d*100)).zfill(2),'G',specs[-1][2],d,['C06','P54']))
    return specs
def model(x,me,i,d):
    m=dict(xyz=x['xyz_m'],edges=x['connectivity'],node_ids=x['node_ids'],member_ids=x['member_ids'],
           mode=me,E=x['E_Pa'].copy(),A=x['area_m2'].copy(),rho=x['density_kg_m3'],fixed=x['fixed'],free=x['free'])
    if me!='H':
        m['member']=x['member_ids'][i]
        m['E' if me=='M' else 'A'][i]*=1-d
    return m
def force(x,m,i,d,key):
    F=getF(x,key)
    if m['mode']=='G' and key=='C06':
        F[3*m['edges'][i]+2]+=d*x['density_kg_m3'][i]*x['length_m'][i]*x['area_m2'][i]*9.81/2
    return F
def deck(t,x):
    actions=[]; lines=[]
    for mid,(tag,me,i,d,load) in enumerate(design(t,x)):
        m=model(x,me,i,d)
        lines+=['FINISH','/CLEAR,NOSTART']+apdl._model(m,f'{mid:02d}')
        for key in load:
            F=force(x,m,i,d,key);n=f'{len(actions)+1:02d}'
            if key!='P54' and tag not in ('G05','G25') and me!='A':
                assert max(abs(F-x[tag+suffix[key]+'_F'].ravel()))<1e-8
                assert np.array_equal(m['E'],x[tag+'__E']) and np.array_equal(m['A'],x[tag+'__A'])
            lines+=apdl._static(m,n,[F],False,tag+'_'+key)
            actions.append((n,f'{mid:02d}',m,tag,i,d,key,F))
    return ('\n'.join(lines+['/EXIT,NOSAVE',''])).encode('ascii'),actions

@contextlib.contextmanager
def mapped(folder):
    assert folder.resolve().parent==OUT/'jobs'
    letter=next(chr(i)+':' for i in range(90,69,-1) if not runner._mapped(chr(i)+':'))
    def subst(arg):
        subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/subst.exe'),letter,arg],
            check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(folder.parent))
    target0=runner._mapped(letter)
    try:
        cwd=Path(letter+'/')/folder.name
        assert target0 and cwd.samefile(folder)
        yield cwd
    finally:
        assert runner._mapped(letter)==target0 and cwd.samefile(folder)
        subst('/D')
def getrun(t,folder,data,execute):
    job=folder.name
    cmd=[str(runner.EXE),'-b','-smp','-np','1','-j',job,'-i','input.dat','-o','solve.out']
    receipt=folder/'receipt.json'
    if not receipt.exists():
        if not execute:raise FileNotFoundError(receipt)
        assert not folder.exists(),('check partial output before retry',folder)
        assert sha(runner.EXE).upper()==runner.EXE_SHA
        folder.mkdir(parents=True);(folder/'input.dat').write_bytes(data)
        with mapped(folder) as cwd,(folder/'launcher.log').open('xb') as log:
            start=time.perf_counter()
            p=subprocess.run(cmd,cwd=str(cwd),env=dict(os.environ,TEMP=str(cwd),TMP=str(cwd),ANSYS_LOCK='ON'),
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=1200)
            r=dict(tag=t,command=cmd,seconds=time.perf_counter()-start,code=p.returncode,
                   exe_sha=runner.EXE_SHA,deck_sha=sha(folder/'input.dat'),log_sha=sha(folder/'solve.out'),
                   tables={p.name:sha(p) for p in folder.glob('*.txt')})
            dump(receipt,r)
    r=json.loads(receipt.read_bytes())
    assert r['tag']==t and r['code']==0 and r['deck_sha']==hashlib.sha256(data).hexdigest()==sha(folder/'input.dat')
    assert r['command']==cmd and r['exe_sha']==runner.EXE_SHA and r['log_sha']==sha(folder/'solve.out')
    assert r['tables']=={p.name:sha(p) for p in folder.glob('*.txt')}
    log=(folder/'solve.out').read_text('latin1')
    assert '*** ERROR ***' not in log and '*** FATAL ***' not in log and '2021 R2' in log
    return log.count('*** WARNING ***'),r['seconds']

def run(t,execute=False):
    x=dev.inputs(t);y=dev.targets(t);data,steps=deck(t,x)
    L,B=geom(x);folder=OUT/'jobs'/('v%02d'%(1+selected.index(t)))
    nw,seconds=getrun(t,folder,data,execute)
    f,c=x['free'],x['fixed']
    heads=[];diffs=[];active={};base={};stats=[]
    for n,mid,m,tag,i,d,key,F in steps:
        if mid not in active:active[mid]=apdl._active(folder,m,mid)
        nodes,bars,_,_=apdl._definitions(m)
        spc=[(nodes[j//3],int(j%3)+1) for j in c]
        def get(q,ids,dim):return apdl._table(folder/(q+n+'.txt'),ids,dim)
        z=get('u',nodes,3).ravel()
        assert np.max(abs(z[c]))<1e-12 and np.array_equal(np.loadtxt(folder/('index'+n+'.txt')),[1,1,1])
        applied=get('force',nodes,3).ravel();assert rel(applied,F)<=1e-11
        got={'u':z[f],'R':get('rf',spc,1).ravel()}
        got['N'],got['rawN']=get('bar',bars,2).T
        ref,_=solve(m,B,L,F)
        ref['rawN']=ref['N']
        info=dict(tag=t,bars=len(bars),job=folder.name,step=n,case=tag,member='' if i<0 else str(x['member_ids'][i]),
                  role='' if i<0 else x['member_role'][i],d=d,load=key,warnings=nw,force_rel=rel(applied,F))
        if key!='P54' and tag not in ('G05','G25') and m['mode']!='A':
            info['archive_max']=max(rel(ref[q],y[tag+suffix[key]+'_'+q]) for q in 'uNR')
            assert info['archive_max']<1e-8,(info,'archive')
        else:info['archive_max']=''
        if tag=='H':base[key]=(got,ref)
        for q in ('u','N','R','rawN'):
            info[q+'_rel']=rel(got[q],ref[q])
            info[q+'_abs']=float(norm(got[q]-ref[q]))
            if q!='rawN':assert info[q+'_rel']<=1e-6,(info,q)
        heads.append(info)
        if tag=='H':continue
        vs=base[key];a=info.copy()
        for q in ('u','N','R','rawN'):
            ap=got[q]-vs[0][q];py=ref[q]-vs[1][q]
            signal=float(norm(py));delta=float(norm(ap-py));limit=signal*1e-6+(1e-11 if q=='u' else 1e-5)
            a[q+'_signal']=signal;a[q+'_error']=delta;a[q+'_limit']=limit
            a[q+'_ratio']=delta/limit
            a[q+'_rel']=delta/signal if signal>0 else ''
            if q!='rawN':assert delta<=limit,(a,q)
            if t==target and tag in ('G3','G05','G25') and key!='WX':
                stats.append(dict(tag=tag,key=key,d=d,q=q,py_norm=signal,ap_norm=float(norm(ap)),abs_diff=delta,
                             py_den=float(norm(ref[q])),ap_den=float(norm(got[q]))))
        diffs.append(a)
    dump(folder/'active_states.json',active)
    writecsv(folder/'totals.csv',heads);writecsv(folder/'increments.csv',diffs)
    print(t,folder.name,len(heads),nw,'warnings',round(seconds,2),'s',flush=True)
    return heads,diffs,stats
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',action='store_true')
    parser.add_argument('--execute',action='store_true')
    opts=parser.parse_args()
    aa=[];bb=[];ss=[]
    for t in selected[:1] if opts.first else selected:
        a,b,s=run(t,opts.execute);aa+=a;bb+=b;ss+=s
    if not opts.first:
        assert len(aa)==159 and len(bb)==140 and len(ss)==24
        writecsv(OUT/'totals.csv',aa);writecsv(OUT/'increments.csv',bb);writecsv(OUT/'rod1035.csv',ss)
        print('totals abs ratios', {q:max(a[q+'_rel'] for a in aa) for q in ('u','N','rawN','R')})
        print('delta / limit', {q:max(b[q+'_ratio'] for b in bb) for q in ('u','N','rawN','R')})
        print('delta abs', {q:max(b[q+'_error'] for b in bb) for q in ('u','N','rawN','R')})
