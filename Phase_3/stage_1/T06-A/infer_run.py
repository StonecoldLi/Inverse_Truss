"""T06-A trusted numerical worker; no file access needed after startup."""
import os,sys,json,time,io,hashlib,math,importlib.util
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import win32security as sec,win32api,win32con
import numpy as np,scipy,threadpoolctl
from scipy.special import expit,log_expit
from scipy.optimize import minimize
A=Path(__file__).resolve().parents[1]
def module(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def encode(d):
    def cast(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    return (json.dumps(d,ensure_ascii=True,separators=(',',':'),allow_nan=False,default=cast)+'\n').encode()
def send(d):
    sys.stdout.buffer.write(encode(d));sys.stdout.buffer.flush()
def ask():return json.loads(sys.stdin.buffer.readline())
def blocked(paths):
    checks={}
    for label,f in paths.items():
        try:
            with open(f,'rb'):pass
        except PermissionError as exc:checks[label]=exc.errno
        else:raise RuntimeError('permission test failed')
    assert len(checks)>=6 and set(checks.values())=={13}
    return checks
if __name__=='__main__':
    assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
    B=A/'T04-B';T=A/'T04-A'
    phys=module(B/'raw/physics.py','mainbranch');compat=module(B/'raw/physics_compat.py','compat')
    cal=module(B/'model.py','cal')
    cal.np=np;cal.expit=expit;cal.log_expit=log_expit;cal.minimize=minimize
    env=phys.original([(T/f).read_bytes() for f in ['core.py','inference.py']])
    # Warm up codec and scipy libraries before reducing permissions.
    packet=io.BytesIO();np.savez(packet,x=np.ones(3));np.load(io.BytesIO(packet.getvalue()))['x'];import encodings.utf_32_le
    e=np.ones(3);assert np.isfinite(phys.posterior(env,e,e,.5*e,0,np.array([True,False,False]))['prob'])
    np.eye(3)@e
    before=threadpoolctl.threadpool_info();assert all(v['num_threads']==1 for v in before)
    check=ask()
    token=sec.OpenProcessToken(win32api.GetCurrentProcess(),win32con.TOKEN_DUPLICATE|win32con.TOKEN_QUERY)
    reduced=sec.CreateRestrictedToken(token,1,[],[],[(sec.ConvertStringSidToSid('S-1-0-0'),0)])
    assert sec.IsTokenRestricted(reduced)
    sec.ImpersonateLoggedOnUser(reduced)
    # No return to the original token during execution. Process exits with the thread.
    gates=blocked(check)
    probes={};count=0;models=0
    for empty in (True,False):
        for name,core in [('original',phys),('compat',compat)]:
            try:
                p=core.posterior(env,e,e,.5*e,None,np.full(3,not empty))
                assert p['logit_in']=='';status='boundary_defined'
            except ValueError:
                assert name=='original';status='ValueError'
            probes[name+('_empty' if empty else '_full')]=status
    send(dict(access=gates,numpy=np.__version__,scipy=scipy.__version__,threads=before,tests=probes))
    while True:
        msg=ask()
        if msg['cmd']=='end':break
        if msg['cmd']=='model':
            assert set(msg)=={'cmd','n','p','q','q_cut','geo','binding'}
            buf=sys.stdin.buffer.read(msg['n']);assert hashlib.sha256(buf).hexdigest()==msg['binding']
            with np.load(io.BytesIO(buf),allow_pickle=False) as x:
                assert set(x.files)=={'T','rho','ids','sigma','loc'}
                args=env,x['T'],x['rho'],x['ids'],x['sigma'],x['loc']
                loc=x['loc']
            baseline=phys.Fitted(*args,True);stress=phys.Fitted(*args,False)
            alternative=compat.Fitted(*args,True)
            model=dict(p=msg['p'],q=msg['q'],q_cut=msg['q_cut'],cuts={'geo10':msg['geo']})
            for size in [0,3]:
                v=dict(score=msg['geo']+1,group_n=4 if not size else 1,tol_ok=1,top='1|2|3' if size else '',
                       first='1' if size else '',failed=0,candidates=3,logit_d=0.,logit_in='')
                z=cal.predict_one(v,model,msg['geo'])
                assert z['cal_in']==(1. if size else 0.) and z['alarm'] and bool(z['refusal'])==bool(not size)
            assert cal.decision(v,msg['geo'],0.,msg['q_cut'])['alarm']==1 and cal.decision(v,msg['geo'],0.,msg['q_cut'])['refusal']==1
            assert not cal.decision(dict(v,score=msg['geo']),msg['geo'],1.,msg['q_cut'])['alarm']
            models+=1;send(dict(ok=1));continue
        assert set(msg)=={'cmd','value','valid','sigma','meta','reference','reads','arithmetic','test'}
        if msg['reference']!='independent_pair' or msg['reads']!=4*len(loc):send({'reject':'protocol'});continue
        meta=msg['meta']
        if meta!=['C06','W+X','Z','mm',hashlib.sha256(loc.tobytes()).hexdigest()]:send({'reject':'binding'});continue
        data=dict(delta_mm=np.asarray(msg['value'],float),valid=np.asarray(msg['valid'],bool),
            sigma_mm=np.asarray(msg['sigma'],float),loads=('C06','W+X'))
        extra=dict(coordinates=loc.copy(),axis='Z',units='mm')
        try:
            fit=baseline if msg['arithmetic']=='direct' else stress
            out=fit(data,**extra)
        except (ValueError,AssertionError) as er:
            if not msg['test']:raise
            send({'reject':'measurement'});continue
        if msg['test']:
            ctrl=alternative(data,**extra)
            for a in ['top','first','score','rate','logit_d','logit_in']:assert ctrl[a]==out[a]
            send({'compatible':1});continue
        out.update({k:v for k,v in cal.predict_one(cal.features(out),model,model['cuts']['geo10']).items() if not k.startswith('matched_')})
        count+=1
        send(out)
    send(dict(done=count,models=models,access_after=blocked(check)))
