"""Per-seed checks on actual training graph, with no parameter update."""
import copy
def weight(net):
    s=hashlib.sha256()
    for k,v in net.state_dict().items():
        s.update(k.encode());s.update(v.detach().cpu().numpy().tobytes())
    return s.hexdigest()
def initial(name):
    torch.manual_seed(seed)
    return Single(name)
def sample(t,ix):
    assert len(ix)==4 and max(ix)<80 and min(ix)>=0 and len(set(ix.tolist()))==4 and not np.isin(ix,t['clean_ix']).any()
    return ft(t['i'][ix],torch.long),ft(t['d'][ix],torch.float32)
def gradcheck(orig,x,y,ix,i,d):
    net=copy.deepcopy(orig).double();g=graph(x,torch.float64);w=packet(y,ix,torch.float64)
    w['delta'].requires_grad_(True)
    def fn():return loss(net.name,net(g,w)[net.name],i,d.double())
    fn().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    out=[]
    for k,p,h in [('delta',w['delta'],1e-7),('locator',net.head.rod.weight,1e-5),('health',net.head.health[-1].weight,1e-5),('encoder',net.encoder.out[0].weight,1e-5)]:
        with torch.no_grad():
            v=p.grad/p.grad.norm();z=p.clone();a=float((p.grad*v).sum())
            p.copy_(z+h*v);fp=float(fn());p.copy_(z-h*v);fm=float(fn());p.copy_(z)
            b=(fp-fm)/(2*h)
            assert a>0 and abs(a-b)<1e-5*(1+abs(a)),(net.name,k,h,a,b)
            out.append(dict(arm=net.name,subset=len(ix),variable=k,h=h,analytical=a,numeric=b,abs_err=abs(a-b)))
    return out
def env():
    return dict(py=sys.version,executable=sys.executable,numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,
                platform=platform.processor(),threads=[torch.get_num_threads(),torch.get_num_interop_threads()])
def precheck():
    rng=np.random.default_rng(seed);models={k:initial(k).eval() for k in arms}
    initial_hash={k:weight(v) for k,v in models.items()}
    inv=[];grad=[];oracle_rows=[];bad=0
    for g in ids[:25]:
        x,y,t=read_graph(g,True)
        ix,i,d=examples(t)
        for q in (dict(y,original=None),dict(y,group=None)):
            try:packet(q,[0])
            except ValueError:bad+=1
        assert (t['ix']==np.arange(80)).all() and t['clean_ix'].tolist()==[80]
        diag=direct_entry(x,y,t)
        for r in oracle(len(x['length_m']),diag['rod_column'],diag['rate']):oracle_rows.append(dict(g=g,**diag,**r))
        for name,net in models.items():
            inv.extend(invariance(net,x,y,ix,g,rng,'before'))
            if g=='00':
                grad+=gradcheck(net,x,y,ix,i,d)
                grad+=gradcheck(net,x,y,ix[1:],i[1:],d[1:])
    assert bad==50 and len(inv)==525 and len(grad)==56
    for r in (.01,.10,.25,.4,.80):oracle(8,1,r)
    assert initial_hash=={k:weight(v) for k,v in models.items()}
    adr='pre/'+str(seed)+'/'
    for k,v in [('invariance',inv),('mapping',oracle_rows),('gradient',grad)]:table(adr+k+'.csv',v)
    rec=dict(seed=seed,env=env(),bound=bound,inputs=log['inputs'],delta_inputs=log['delta_inputs'],weights=initial_hash,
        rejected=bad,transforms=len(inv),max_transform=max(q['max_error'] for q in inv),mapping=len(oracle_rows),grad=len(grad),
        max_grad=max(q['abs_err'] for q in grad),updates=0,threads=threads(),ok=True)
    dump(adr+'ok.json',rec)
    log.update(preflight=sha(adr+'ok.json'))
def require_check(name,net):
    k='pre/'+str(seed)+'/ok.json';c=obj(k)
    assert c['env']==env() and c['ok'] and c['bound']==bound and c['delta_inputs']==log['delta_inputs'] and c['inputs']==log['inputs']
    assert weight(net)==c['weights'][name]
    log.update(preflight=sha(k))
