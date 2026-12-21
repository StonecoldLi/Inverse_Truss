from physics import *
PINS=['10eb368495506fc7a0c6e66af58a9dd54d2bf4bb950825f7f77c16c0036ea26f','9e5fa9258bfebb97df885595879debe8f754f187616dddb898fdf460baa0f2b9']
def main():
    need(not (D/'pin.json').exists(),'previous registration')
    catalog=obj(OLD/'catalog.json')
    groups=[];plan={};pts=[];acts=[];pin={}
    for j,g in enumerate(G):
        a=catalog[tag(g)]
        need(a['tag']==tag(g) and a['role']=='dev' and a['inputs_sha']==hashfile(source(g))==PINS[j],g)
        groups.append(dict(graph=g,tag=tag(g),parent=a['parent'],group='dev_design',members=[336,432][j],points=[72,120][j],sparse=[8,12][j],bound='all loads,rates,layouts,noise,healthy,permutations',inputs_sha=PINS[j]))
    need(len(set(r['parent'] for r in groups))==2,'parent')
    table('split.csv',groups)
    for j,g in enumerate(G):
        t=time.perf_counter()
        keys='xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa density_kg_m3 length_m ball_mass_kg other_mass_kg gravity_m_s2 nu outer_diameter_m wall_m'.split()
        with np.load(source(g),allow_pickle=False) as z:
            x={k:z[k] for k in keys}
            x['force']=np.stack([z['H__direct_combo__C06_F']]+[z['H__basis__'+v+'_F'] for v in loads[1:]])
        x['pick']=layout(x)
        p=psize(x);ns=x['node_ids'][x['pick']]
        need(ns[:p].tolist()==['9 98 93 62 32 80 75 66','2 69 28 43 91 6 65 48 22 109 11 67'][j].split(),'layout')
        need(len(x['member_ids'])==groups[j]['members'] and len(ns)==groups[j]['points'],'counts')
        need(np.array_equal(np.sort(np.r_[x['fixed'],x['free']]),np.arange(x['xyz_m'].size)),'partition')
        s=Truss(x);x.update(T=s.T,base=s.base,rho=s.rho,sigma=s.sigma)
        if g=='C2':
            y=obj(PRE/'visible/model.json')
            for k in keys[:-3]:need(np.array_equal(x[k],y[k]),k)
            need(np.array_equal(x['force'][:2],y['force_N']) and ns.tolist()==y['sensors']==[q['node'] for q in read(PRE/'layout.csv')],'K2a')
            need(max(abs(x['sigma'][:2]-y['sigma_mm']))<1e-12,'pin C2 sigma')
            x['sigma'][:2]=y['sigma_mm']
        for r,i in enumerate(x['pick']):
            pts.append(dict(graph=g,rank=r+1,node=ns[r],dof=3*i+2,free_row=s.rows[r],sparse=int(r<p),x=x['xyz_m'][i,0],y=x['xyz_m'][i,1],z=x['xyz_m'][i,2]))
        for k,(r,l,kind) in enumerate(actions(x)):
            acts.append(dict(graph=g,action=k,kind=kind,rank=r+1,node=ns[r],load=loads[l],axis='Z',current=1,archived_healthy=1))
        file='registry/'+g+'.npz'
        save(file,**x)
        pin[g]=hashfile(file)
        plan[g]=dict(**groups[j],sigma=x['sigma'],first_prepare_ms=(time.perf_counter()-t)*1e3,den_min=s.den,max_balance=max(s.balance),max_bres=s.bres,actions=len(actions(x)),seed=211251+j)
        print(g,plan[g])
    table('layout.csv',pts);table('actions.csv',acts)
    ref={str(k.relative_to(ROOT).as_posix()):hashfile(k) for k in (TODO,K1,K2,PRE/'visible/model.json',PRE/'layout.csv',OLD/'catalog.json')}
    (D/'checklist_before.txt').write_bytes(TODO.read_bytes())
    dump('config.json',dict(version='1.0',time=now(),reference=ref,graphs=plan,loads=loads,holdout='S_half',rates=[.1,.25,.5,.8],domain=[0,.8],noise=['main','fixed'],repetitions=4,calibration=512,health=512,alarm_order=488,plan_sha=hashfile('plan.md'),scripts={s:hashfile(s) for s in ('register.py','physics.py','run.py')}))
    dump('pin.json',pin)
    return pin
