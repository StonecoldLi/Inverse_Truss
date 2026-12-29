"""CPU-only end-to-end check, no project directory, external program or network needed."""
from inverse import *
from inspect_case import triage
from augment import augment
from validate_case import verify
from average_frames import average,write
from support import robust,calibrate_support
from predict import calculate
from scorer import rank
from healthy_calibration import fit
from tempfile import TemporaryDirectory
from shutil import copy2
from copy import deepcopy
root=Path(__file__).resolve().parent
def close(v,q):
    if hasattr(v,'tolist'):v=v.tolist()
    if isinstance(v,dict):
        assert set(v.keys())==set(q),(set(v),set(q))
        for k in v:close(v[k],q[k])
    elif isinstance(v,(list,tuple)):
        assert len(v)==len(q)
        for x,y in zip(v,q):close(x,y)
    elif isinstance(v,(int,float)) and not isinstance(v,bool):
        assert np.isclose(v,q,rtol=1e-6,atol=2.e-7),(v,q)
    else:assert v==q,(v,q)
def refuse(fun,*args):
    try:fun(*args)
    except (ValueError,KeyError):return
    raise AssertionError('expected invalid input to be rejected')
def test(tmp):
    for case in ['grid','truss','defer','reversal','healthy','hybrid','repeat']:
        s0=root/case;t=tmp/case;t.mkdir()
        for file in ['model.json','readings.csv','calibration.json']:copy2(s0/file,t/file)
        if (s0/'raw.csv').exists():
            x=csv_in(s0/'raw.csv');v=average(x)
            assert fingerprint(read(t/'model.json'),v)==read(t/'calibration.json')['fingerprint']
            refuse(average,x[1:]);refuse(average,x+[x[-1]])
            write(v,t/'new.csv')
            for i,j in zip(v,csv_in(t/'readings.csv')):
                for k in ['healthy','current','sd_frame']:close(i[k],float(j[k]))
        assert len(list(t.iterdir()))<5 and not (t/'evaluation_only.json').exists()
        d=tmp/(case+'_result');triage(t,d)
        pred=read(d/'prediction.json');close(pred,read(s0/'prediction.json'))
        m=read(t/'model.json');S=Structure(m);rows=csv_in(t/'readings.csv');cal=read(t/'calibration.json')
        expected=deepcopy(m)
        if pred['write_member1']:expected['EA_N'][pred['write_member1']-1]*=1-pred['d_write']
        close(read(d/'proposed_model.json'),expected)
        assert len(csv_in(d/'sensitivity.csv'))==len(m['ends1'])
        refuse(infer,S,m,rows[::-1],cal)
        refuse(Structure,dict(m,ends1=[[1,1.4]]+m['ends1'][1:]))
        refuse(S.channels,[dict(rows[0],unit='mm')])
        refuse(S.channels,[dict(rows[0],current='nan')])
        refuse(S.channels,rows+[rows[0]])
        if (s0/'additional.csv').exists():
            extra=csv_in(s0/'additional.csv');a=augment(m,rows,cal,extra)
            close(a,read(s0/'augmented.json'));refuse(augment,m,rows,cal,extra[:-1])
            assert set(x['member1'] for x in a['suspects'])==set(x['member1'] for x in pred['suspects'])
        # Only after decisions, introduce held inputs into a separate evaluation step.
        copy2(d/'prediction.json',t/'prediction.json');copy2(s0/'evaluation_only.json',t/'evaluation_only.json')
        close(verify(t),read(s0/'verification.json'))
        newforces=read(t/'evaluation_only.json')['new_loads_N']
        load=dict(units='N',positive_Z='up',free_dof0=m['free_dof0'],labels=['half','oblique','point'],forces_N=newforces)
        u,n=calculate(read(d/'proposed_model.json'),load,tmp/(case+'_pred'))
        ur,nr=S.response(newforces,pred['write_member1'],pred['d_write'])
        assert np.max(abs(u-ur))<2.e-11 and np.max(abs(n-nr))<1.e-4
        if case=='truss':
            blank=[dict(i,current='',healthy='') for i in rows]
            tau=calibrate_only(S,m,blank,240,400);refuse(infer,S,m,blank,tau)
            clean=tmp/'controls';clean.mkdir();rg=np.random.default_rng(400)
            files=[]
            for j in range(240):
                f=clean/f'{j}.csv';files.append(f)
                write([dict(q,healthy=0.,current=noise*math.sqrt(2)*float(q['sd_frame'])) for q,noise in zip(rows,rg.standard_normal(len(rows)))],f)
            ctl=fit(m,files)
            for k in ['alarm','strict']:close(ctl[k],tau[k])
            refuse(fit,m,files+[files[0]])
            acal=calibrate_support(S,m,rows,300,402);a=robust(S,m,rows,acal)
            assert a['write_member1'] is None and a['decision']!='update'
            refuse(infer,S,m,rows,acal);refuse(robust,S,m,rows,tau)
    assert rank([1.,0.,0.,0.,-1])[1]==[1] and rank([0.]*6)[1]==[]
    assert release(None,0.,status='failed')['alarm'] is None
    assert release(None,0.,status='failed',stage='post',confirmed=True)['alarm'] is True
    p=Model(np.zeros((6,2)),np.zeros(6),['a','b','c']*2).score(np.zeros(2),return_moments=False)
    assert not release(p,p['score'])['alarm']
    assert release(p,p['score']-1.)['alarm'] and release(p,p['score']-1.)['write'] is None
    print('PASS | 7 input-only inferences, 7 post-decision checks, 4 augmentations, 2 raw-frame cases, rank, control calibration and rejected malformed data')
if __name__=='__main__':
    with TemporaryDirectory() as path:test(Path(path))
