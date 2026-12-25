"""Pure Python development example. Only shipped measurements are accepted by the CLI."""
import copy,hashlib,json,math,os,sys,time
from pathlib import Path

def require(check,where):
    if not check:raise ValueError(where)

def examine(model,obs):
    require(isinstance(obs,dict) and set(obs)=={'units','sd_definition','nodes','loads','delta','sd','valid'},'whitelist')
    for k in ['sd_definition','nodes','loads','sd','units']:
        require(obs[k]==model[k],k)
    p=len(model['nodes'])
    require(len(obs['delta'])==len(obs['valid'])==p and p==12,'shape')
    x=[];s=[]
    for row,mask,sd in zip(obs['delta'],obs['valid'],model['sd']):
        require(len(mask)==len(row)==2 and all(v is True for v in mask),'missing')
        for u,z in zip(row,sd):
            require(type(u) in (int,float) and math.isfinite(u) and z>0,'nonfinite')
            x.append(u)
            s.append(math.sqrt(2)*z)
    require(len(model['ids'])==len(set(model['ids']))==len(model['T_mm'])==len(model['rho'])==480,'template')
    measured=[u/z for u,z in zip(x,s)]
    r0=math.hypot(*measured)
    scores=[]
    for i,h,T in zip(model['ids'],model['rho'],model['T_mm']):
        raw=[a for t in T for a in t]
        require(0<h<=1+1e-10 and len(raw)==len(x) and all(map(math.isfinite,raw)),'coefficients')
        t=[a/z for a,z in zip(raw,s)]
        norm2=math.fsum(a*a for a in t)
        b=math.fsum(a*y for a,y in zip(t,measured))
        limit=.8/(1-.8*h)
        c=min(max(0.,b/norm2),limit) if norm2*limit*limit>1e-14 else 0.
        r=math.hypot(*(y-c*a for a,y in zip(t,measured)))
        scores.append((r,i,min(.8,c/(1+c*h))))
    scores.sort(key=lambda a:a[0])
    tol=1e-7+1e-10*r0
    first_group=sum(r<=scores[0][0]+tol for r,i,d in scores)
    end=0
    while end<3:
        j=end+1
        while j<len(scores) and scores[j][0]<=scores[end][0]+tol:j+=1
        if j>3:break
        end=j
    rank=[dict(member=i,d=d,residual=r) for r,i,d in scores[:end]]
    score=max(0.,r0**2-scores[0][0]**2)
    alarm=score>model['cut'] and r0-scores[0][0]>tol
    no_list=alarm and not rank
    return dict(registered_development_only=True,nominal_graph=model['tag'],current_readings=len(x),
        baseline_readings=len(x),candidates=len(scores),health_norm=r0,score=score,threshold=model['cut'],
        alarm=alarm,abstain=no_list,tied_first=first_group,debug_before_alarm=rank,
        reported=[a['member'] for a in rank] if alarm else [],unique_first=rank[0] if alarm and first_group==1 else None)

def check_inputs(model,obs):
    passed=[]
    for error in ('field','load','order','units','missing','sd','nan','bool','size'):
        bad=copy.deepcopy(obs)
        if error=='field':bad['member']='hidden'
        if error=='load':bad['loads'].reverse()
        if error=='order':bad['nodes'].reverse()
        if error=='units':bad['units']='m'
        if error=='missing':bad['valid'][0][0]=False
        if error=='sd':bad['sd'][1][0]=0.
        if error=='nan':bad['delta'][0][0]=float('nan')
        if error=='bool':bad['delta'][0][0]=True
        if error=='size':bad['delta'].pop()
        try:examine(model,bad)
        except ValueError:passed.append(error)
        else:raise AssertionError(error)
    z=copy.deepcopy(obs);z['delta']=[[0.,0.] for p in obs['delta']]
    reply=examine(model,z)
    require(not reply['alarm'] and not reply['reported'] and reply['tied_first']==480,'zero')
    return passed+['zero']

def main():
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.argv[1:] in (['A'],['B'],['checks']),
            'Use python -I -B match.py A, B, or checks')
    start=time.perf_counter()
    root=Path(__file__).resolve().parent
    token=sys.argv[1]
    registered={'model.json','catalog.json'}|({'A.json','B.json'} if token=='checks' else {token+'.json'})
    opened=[]
    def hook(name,args):
        if name!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if p.parent!=root or p.name not in registered or args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND):
            raise PermissionError(p.name)
        opened.append(p.name)
    sys.addaudithook(hook)
    hashes=json.loads((root/'catalog.json').read_bytes())
    def get(name):
        raw=(root/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==hashes[name],name)
        return json.loads(raw)
    model=get('model.json')
    if token=='checks':out={k:check_inputs(model,get(k+'.json')) for k in ['A','B']}
    else:out=examine(model,get(token+'.json'))
    print(json.dumps(dict(result=out,read=opened,elapsed_ms=1000*(time.perf_counter()-start)),allow_nan=False,indent=2))

if __name__=='__main__':main()
