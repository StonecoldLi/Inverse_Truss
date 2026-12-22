"""Use -I -B, one project-audited process per stage."""
import os,sys,importlib,traceback,platform,time
from pathlib import Path
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
need(Path.cwd()==D and sys.flags.isolated and not sys.flags.optimize and sys.dont_write_bytecode,'-I -B cwd')
job=sys.argv[1]
module=dict(register='create',generate='create',separate='separate',fitcheck='neural',audit='initial',a0='initial',grad='gradients',score='report',c10='initial',finish='report',
    diagnostic='advanced',a1='advanced',pairs='advanced',precheck='neural',train='neural',infer='neural',validate='validation')[job]
func='main' if job in ('grad','validate') else job
start=time.perf_counter()
stamp=datetime.datetime.now().strftime('%H%M%S_%f')
log='logs/'+job+'_'+stamp
histories={TODO,T1/'split.csv',T1/'config.json',T1/'verification/positions.csv',T1/'verification/packets.csv',T1/'verification/layout_audit.csv',
    OLD/'train/n25.json',OLD/'dev/catalog.json',TB/'validation/near_zero.csv',TB/'K2b/README.md',TB/'K2b/comparison.csv',
    *[D.parent/f/'decision.md' for f in ('T01_Review_KR/v1.2','T02-A_Review_KR','T02-B_Review_KR')]}
events=[]
allowed=set()
def hook(ev,a):
    if ev not in ('open','os.listdir','os.scandir','os.rename') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(ROOT):return
    if ev=='os.rename':
        target=Path(os.path.abspath(os.fsdecode(a[1])))
        need(job=='separate' and p in (D/'visible',D/'fit') and target==D/'private'/'raw'/p.name,'rename')
        events.append(dict(time=now(),event='rename-target',path=target.relative_to(ROOT).as_posix(),write=1,allowed=1))
    write=ev=='os.rename' or ev=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=False
    if p.is_relative_to(D):
        k=p.relative_to(D).as_posix()
        pre=k.split('/')[0]
        ok=job in ('register','generate','separate','audit','score','finish','validate')
        if job=='validate' and write and pre=='replay':ok=False
        if job not in ('register','generate','separate','audit','score','finish','validate'):
            rw={'a0':['a0'],'c10':['c10'],'a1':['adv'],'diagnostic':['adv'],'pairs':['adv'],'grad':['grad'],
                'precheck':['nn'],'train':['nn'],'infer':['nn'],'fitcheck':['revision']}[job]
            fit_job=job in ('precheck','train','fitcheck')
            if fit_job:ro=['fit_delta','targets','clean_delta']
            elif job in ('diagnostic','grad'):ro=['targets']
            else:ro=['replay']+(['nn','a0'] if job in ('pairs','c10') else [])
            ok=pre in rw or (not write and (pre in ro+['registry'] or k in ('run.py','common.py',module+'.py','observations.py','pins.json','delta_pins.json') or pre=='__pycache__'))
            if job=='fitcheck' and pre=='revision':ok=write and k=='revision/fitcheck.csv'
            if fit_job and pre in ('registry','targets','fit_delta','clean_delta') and p.suffix=='.npz':ok=ok and p.stem in ids(25)
        ok=ok or pre=='logs' and k.startswith(log) or (p==D and ev!='open')
    elif not write and ev=='open':
        if job=='register':ok=p in histories or p in allowed
        if job=='grad':ok=p==ROOT/'Phase_2/stage_2/05/gate.py'
    events.append(dict(time=now(),event=ev,path=p.relative_to(ROOT).as_posix(),write=int(write),allowed=int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
rec=dict(stage=job,started=now(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,cpu=platform.processor(),ok=False)
try:
    import numpy as np,scipy,scipy.linalg,psutil
    if job in NET or job=='fitcheck':
        import torch
        torch.set_num_threads(1)
        if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
        rec['torch_threads']=[]
        rec.update(torch=torch.__version__,device='cpu')
    try:import threadpoolctl as ctl
    except ModuleNotFoundError:
        spec=importlib.util.spec_from_file_location('threadpoolctl','D:/anaconda/Lib/site-packages/threadpoolctl.py')
        ctl=importlib.util.module_from_spec(spec);spec.loader.exec_module(ctl)
    def measure():
        np.eye(2)@np.eye(2)
        v=ctl.threadpool_info()
        need(v and all(t['num_threads']==1 for t in v),'threads '+str(v))
        if job in NET or job=='fitcheck':
            z=dict(intra=torch.get_num_threads(),interop=torch.get_num_interop_threads())
            rec['torch_threads'].append(z);need(z==dict(intra=1,interop=1),'torch threads')
        return v
    rec.update(numpy=np.__version__,scipy=scipy.__version__,before=measure(),sources={f:hashfile(f) for f in ('run.py','common.py',module+'.py')})
    if job=='register':
        for r in read(T1/'split.csv')+list(obj(OLD/'dev/catalog.json').values()):
            tag=r['tag'];part=tag.split('_')[0];need(part in ('train','dev') and Path(tag).name==tag,tag)
            allowed.add(OLD/part/tag/'main_x.npz')
        allowed.update(T1/'visible/observations'/(a['token']+'.json') for a in read(T1/'verification/packets.csv') if a['key'].endswith('/H'))
    for helper in ('observations.py','initial.py','create.py','separate.py','reconciliation.py','report.py'):
        if helper=='observations.py' or job=='validate' or job in ('score','separate') and helper!='reconciliation.py':
            rec['sources'][helper]=hashfile(helper)
    if job in (*NET,'fitcheck','a0','a1','grad','diagnostic','c10','pairs'):
        pins=obj('delta_pins.json')
        rec['bindings']=hashfile('pins.json');rec['delta_bindings']=hashfile('delta_pins.json')
        need(pins['raw_pin']==rec['bindings'],'lineage')
        training=job in ('train','precheck','fitcheck')
        folders=['registry']+(['fit_delta','targets','clean_delta'] if training else ['targets'] if job in ('grad','diagnostic') else ['replay'])
        for folder in folders:
            for g in ids(25 if training or folder=='targets' else 55):
                k=folder+'/'+g+'.npz'
                need(hashfile(k)==pins['files'][k],k)
    m=importlib.import_module(module)
    need(Path(m.__file__).resolve()==D/(module+'.py'),'module')
    rec['result']=getattr(m,func)()
    rec.update(after=measure(),ok=True)
except BaseException:
    rec['error']=traceback.format_exc();raise
finally:
    es=events.copy()
    rec.update(finished=now(),seconds=time.perf_counter()-start,events=len(es),blocked=sum(1-r['allowed'] for r in es))
    if 'psutil' in globals():rec['peak_bytes']=psutil.Process().memory_info().peak_wset
    print(job,rec['ok'],rec['seconds'],len(es),rec['blocked'],log)
    table(log+'.csv',es);dump(log+'.json',rec)
