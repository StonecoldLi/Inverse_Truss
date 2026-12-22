"""Reconcile already frozen B, BX, Bplus, Mask and Shuffle using only difference features.
Never write predictions. Permit nominal graphs, replay and committed results only."""
from pathlib import Path
import sys,os,platform,time,importlib.util,traceback
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
need(Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize,'-I -B')
started=time.perf_counter()
prefix='checks/control_'+datetime.datetime.now().strftime('%H%M%S_%f')
events=[]
def guard(ev,args):
    if ev not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(bytes,str,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    write=ev=='open' and bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    k=p.relative_to(D).as_posix() if p.is_relative_to(D) else 'outside'
    allowed=(k.startswith(prefix) if write else (k in ('recheck.py','common.py','neural.py','observations.py','delta_pins.json','checks/replay.csv','pins.json',
        'nn/model.pt','nn/inference.json','.') or k.startswith('__pycache__/') or
        k in {s+'/'+g+'.npz' for s in ('nn','registry','replay') for g in ids()}))
    events.append(dict(at=now(),event=ev,path=k,write=int(write),allowed=int(allowed)))
    if not allowed:raise PermissionError(k)
sys.addaudithook(guard)
meta=dict(stage='recheck',started=now(),cpu=platform.processor(),torch_threads=[],exe=sys.executable,command=[sys.executable,'-I','-B',*sys.argv],ok=False,optimizer_updates=0)
try:
    import neural as n
    import torch,numpy as np,psutil
    import scipy
    n.configure()
    try:import threadpoolctl as ctl
    except ModuleNotFoundError:
        spec=importlib.util.spec_from_file_location('threadpoolctl','D:/anaconda/Lib/site-packages/threadpoolctl.py')
        ctl=importlib.util.module_from_spec(spec);spec.loader.exec_module(ctl)
    def measure():
        np.eye(2)@np.eye(2)
        v=ctl.threadpool_info()
        need(torch.get_num_threads()==torch.get_num_interop_threads()==1 and v and all(t['num_threads']==1 for t in v),'thread')
        meta['torch_threads'].append(dict(intra=torch.get_num_threads(),interop=torch.get_num_interop_threads()))
        return v
    index=obj('nn/inference.json');pins=obj('pins.json')
    delta=obj('delta_pins.json')
    need(hashfile('nn/model.pt')==index['model'] and hashfile('pins.json')==index['inputs']==delta['raw_pin'],'frozen')
    need(index['source'] in (hashfile('neural.py'),'53575bfc8ed52adcf075afac8f204bcb704b9115c5d4c8b5aafd2c8a1a4ad532'),'model lineage')
    meta.update(scipy=scipy.__version__,sources={k:hashfile(k) for k in ('recheck.py','neural.py','observations.py','common.py')},
                original_network=index['source'],delta_bindings=hashfile('delta_pins.json'))
    meta.update(python=sys.version,torch=torch.__version__,numpy=np.__version__,before=measure(),device='cpu',source=hashfile('recheck.py'),
                model=index['model'],replay=hashfile('checks/replay.csv'),prediction_index=hashfile('nn/inference.json'))
    net=n.Network().eval()
    with (D/'nn/model.pt').open('rb') as f:net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    net.requires_grad_(False)
    hashes={t['g']:t['replay_sha'] for t in read('checks/replay.csv')}
    checks=[]
    with torch.inference_mode():
        for g in ids():
            reg='registry/'+g+'.npz';obs='replay/'+g+'.npz';saved='nn/'+g+'.npz'
            need(pins[reg]==hashfile(reg) and hashes[g]==hashfile(obs) and index['files'][saved]==hashfile(saved),g)
            need(delta['files'][obs]==hashes[g] and delta['files'][reg]==pins[reg],g)
            raw_graph,a,_=n.read_graph(g)
            x=n.graph(raw_graph)
            count=len(a['valid']);modes=n.METHODS
            values={m:{key:[] for key in ('score','logits','d','lo','hi')} for m in modes}
            for start in range(0,count,8):
                w=n.packet(a,slice(start,start+8))
                for keys in [('B','BX'),('Bplus',),('Mask',),('Shuffle',)]:
                    control=keys[0] in ('Mask','Shuffle')
                    names=('B',) if control else keys
                    output=net(x,n.alter(w,keys[0]) if control else w,names)
                    for m,name in zip(keys,names):
                        for key,v in n.results(name,output[name]).items():values[m][key].append(v.numpy().copy())
            with np.load(saved,allow_pickle=False) as ref:
                for m in modes:
                    diff=0.;unadjusted=0.
                    for key,blocks in values[m].items():
                        q=np.concatenate(blocks);prior=ref[m+'_'+key]
                        unadjusted=max(unadjusted,float(np.max(abs(q-prior))))
                        if m=='Mask':
                            for scale in np.unique(a['sigma_mm'],axis=0):
                                rows=np.all(a['sigma_mm']==scale,axis=1)
                                need(np.max(abs(q[rows]-q[rows][0]))<1e-5,'mask')
                                q[rows]=q[rows][0]
                        diff=max(diff,float(np.max(abs(q-prior))))
                        need(np.array_equal(q,prior),(g,m,key,diff))
                    checks.append(dict(g=g,method=m,rows=count,fields=5,raw_max=unadjusted,max_after_original_mask_rule=diff))
    need(len(checks)==275 and sum(q['rows'] for q in checks)==6211*5,'denominator')
    table(prefix+'_matches.csv',checks)
    meta.update(ok=True,after=measure(),checks=len(checks),modes=list(modes),rows=6211*5,max_diff=max(q['max_after_original_mask_rule'] for q in checks),
                peak_bytes=psutil.Process().memory_info().peak_wset)
except BaseException:
    meta['error']=traceback.format_exc()
    raise
finally:
    audit=events.copy()
    meta.update(finished=now(),events=len(audit),blocked=sum(1-q['allowed'] for q in audit),seconds=time.perf_counter()-started)
    table(prefix+'_events.csv',audit);dump(prefix+'.json',meta)
    print(prefix,meta['ok'],meta['seconds'],meta['blocked'])
