"""Explicit six raw noise frames per load/channel. No new underlying structures."""
from plans import *
from evaluate import *
import multiprocessing as mp
def main():
 p3=1.25/np.sqrt(3.);p1=1.25*np.sqrt(.6)
 spec={v:dict(axes='Z',pct=85,sd=s,kind=v) for v,s in [('equal',p3),('shared',p1),('pairs',p3)]}
 save('raw_frames',612,families['cyl'],60000,spec,primary=['equal','shared'])
 plan=readj(OUT/'plans/raw_frames.json')
 r=OUT/'runs/raw_frames';r.mkdir(exist_ok=False)
 snap=snapshot(plan);snap['code']['frames_raw.py']=sha(__file__);snap['raw_cost_factor']=3
 dump(r/'start.json',snap)
 for k in ['keys','channel','issued','truth','inferred']:(r/k).mkdir()
 pc,cc=mp.Pipe();p=mp.Process(target=worker_entry,args=(cc,));p.start();cc.close()
 tim=[];equiv=[]
 try:
  for g,nn in zip(plan['graphs'],counts(plan)):
   M=model(g);tok,st,t,d=roster(M,plan,nn);n=len(d)
   np.savez(r/f'keys/g{g}.npz',token=tok,cal=st==0)
   np.savez(r/f'truth/g{g}.npz',token=tok,st=st,t=t,d=d)
   for name,k in spec.items():
    tic=time.perf_counter();c=config(M,k);T=template(M,c)
    pc.send(('new',(T,M.rho,M.w)));assert pc.recv()=='ready'
    record=maskrecord(M,c)
    record.update(raw_cost=3*c.cost,reference_readings=(1 if name=='shared' else 3)*c.cost//2,current_readings=(5 if name=='shared' else 3)*c.cost//2,load_cycles=12,frame_sd_um=1.25,mean_equivalent_sd_um=c.s.sd)
    dump(r/f'channel/{name}_{g}.json',dict(mask=record,template=tag(T)))
    rg=rng(612,36,g);hh=hashlib.sha256();pred=[];times=[]
    for j in range(0,n,384):
     ix=slice(j,min(j+384,n));nt=len(t[ix])
     phys=signal(M,c,t[ix],d[ix])*np.sqrt(2)*c.s.sd
     healthy=(M.U[c.rows,:2].T.ravel()*1.e6)[None,:]
     frames=rg.standard_normal((6,nt,phys.shape[1]))*1.25+healthy[None,:,:]
     if name=='equal':
      obs=(frames[3:]+phys).mean(0)-frames[:3].mean(0)
     elif name=='shared':
      obs=(frames[1:]+phys).mean(0)-frames[0]
     else:obs=((frames[3:]+phys)-frames[:3]).mean(0)
     Y=obs/(np.sqrt(2)*c.s.sd)
     hh.update(Y.tobytes());pc.send(('batch',(Y,'B',False)))
     a,b=pc.recv()
     if isinstance(a,str):raise RuntimeError(b)
     pred.append(a);times.append(b)
    q={k:np.concatenate([a[k] for a in pred]) for k in pred[0]}
    assert all(len(v)==n and np.isfinite(v).all() for v in q.values())
    np.savez(r/f'inferred/{name}_{g}.npz',token=tok,**q)
    tim.append(dict(g=g,config=name,n=n,cost=3*c.cost,p=c.p,seconds=time.perf_counter()-tic,solver_s=sum(times),batch_size=384,median_batch_s=np.median(times),p95_batch_s=np.quantile(times,.95),digest=hh.hexdigest()))
   tab(r/'timing.csv',tim);print(g,flush=True)
 finally:
  if p.is_alive():pc.send(('exit',None))
  p.join();pc.close()
 assert p.exitcode==0
 dump(r/'submitted.json',dict(time=time.strftime('%FT%T%z'),start=sha(r/'start.json'),files=frozen(r/'inferred','*.npz'),keys=frozen(r/'keys','*.npz'),truth=frozen(r/'truth','*.npz'),mask=frozen(r/'channel','*.json'),failures=[]))
 calibrate(r);evaluate('raw_frames')
 for g in plan['graphs']:
  h=one(r,g,'equal');u=one(r,g,'pairs')
  equiv.append(dict(g=g,n=len(h.a.token),score_abs_max=abs(h.a.score-u.a.score).max(),d_abs_max=abs(h.o.dwrite-u.o.dwrite).max(),alarm_diff=(h.o.alarm!=u.o.alarm).sum(),list_diff=np.any(h.o.issued!=u.o.issued,axis=1).sum(),strict_diff=(h.o.strict!=u.o.strict).sum()))
 tab(r/'equivalent.csv',equiv)
if __name__=='__main__':main()
