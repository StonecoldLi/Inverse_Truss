"""Two explicit paired-input reproductions, one balanced repeat and one hybrid."""
from samples import *
from average_frames import average,reading_count
def run():
 records=[]
 for case,arm,batch in [('repeat','equal','raw_frames'),('hybrid','JG','confirm')]:
  g=25;r=OUT/'runs'/batch;M=model(g);z=one(r,g,arm)
  # Choose a reproducible positive-control row, no adaptation of the detector.
  i=int(np.flatnonzero(z.D&z.o.strict&z.right)[0])
  plan=readj(r/'start.json')['plan'];spec=plan['spec'][arm];c=config(M,spec);m=nominal(M);s=Structure(m)
  dest=OUT/'toolkit'/case;dest.mkdir(exist_ok=True,parents=True)
  t=int(z.y.t[i])+1;d=float(z.y.d[i]);n=len(z.y.d)
  U0,_=s.response(M.F[:,c.ld]);U,_=s.response(M.F[:,c.ld],t,d)
  head=[dict(kind='node',id1=M.free[j]//3+1,axis='XYZ'[M.free[j]%3],unit='um') for j in c.rows]
  head.extend([dict(kind='strain',id1=j+1,axis='axial',unit='ue') for j in c.me])
  sig=np.r_[np.full(len(c.rows),1.25),np.ones(len(c.me))]
  width=len(head);u=np.stack([H(M,c,W).T*1e6 for W in [U0,U]])
  if case=='repeat':
   rg=rng(612,36,g);offset=0
   for j in range(0,n,384):
    y=rg.standard_normal((6,min(n-j,384),2*width))
    if j<=i<j+384:break
   noise=y[:,i-j,:].reshape(2,3,2,width)
  else:noise=replay(M,c,plan,i,t-1,d)[:,None,:,:]
  frames=u[:,None,:,:]+noise*sig
  raw=[dict(load=M.load[k],**ch,sd_frame=sig[h],state=st,rep=j+1,value=frames[a,j,l,h])
      for l,k in enumerate(c.ld) for h,ch in enumerate(head) for a,st in enumerate(['healthy','current']) for j in range(noise.shape[1])]
  tab(dest/'raw.csv',raw);rows=average(readt(dest/'raw.csv'));tab(dest/'readings.csv',rows)
  dump(dest/'model.json',m);cuts=readj(r/'cuts.json')
  cal=dict(fingerprint=fingerprint(m,rows),alarm=cuts[arm+'_960']['tau'],strict=cuts[arm+'_995']['tau'],n=cuts[arm+'_960']['n'],scope=f'{batch}, arm {arm}, cylinder mixture 25-34')
  dump(dest/'calibration.json',cal)
  y=infer(s,m,readt(dest/'readings.csv'),cal);dump(dest/'prediction.json',y)
  e=abs(y['score']-z.a.score[i])
  assert e<1e-5 and y['readings']==len(raw) and [a['member1'] for a in y['suspects']]==[j for j in z.o.issued[i] if j>0]
  assert y['write_member1']==t and abs(y['d_write']-z.o.dwrite[i])<1e-7
  new=validation(M)
  dump(dest/'evaluation_only.json',dict(g=g,row=i,token=int(z.y.token[i]),member1=t,d=d,new_loads_N=new.F))
  dump(dest/'verification.json',verify(dest))
  records.append(dict(case=case,batch=batch,arm=arm,g=g,row=i,n=len(raw),member1=t,d=d,estimate=y['d_write'],solver_abs_err=e))
 tab(OUT/'audit/raw_replay.csv',records);print(records)
if __name__=='__main__':run()
