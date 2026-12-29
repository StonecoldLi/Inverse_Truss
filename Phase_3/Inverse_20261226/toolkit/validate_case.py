"""Post-submission evaluator only. Reassembles K with the proposed EA."""
from inverse import *
def verify(r):
 s=Structure(read(r/'model.json'))
 out=read(r/'prediction.json');h=read(r/'evaluation_only.json')
 loads=np.array(h['new_loads_N']);truth=h['member1'];d=h['d']
 U0,N0=s.response(loads)
 U,N=s.response(loads,truth or None,d)
 U1,N1=s.response(loads,out['write_member1'],out['d_write'])
 res=[];z=s.free%3==2
 for j in range(3):
  i=N0[:,j].argsort()[:math.ceil((N0[:,j]<-1.e-7).sum()*.1)]
  def metric(W,Z):
   return dict(z_rmse_um=math.sqrt(np.mean((W[z,j]-U[z,j])**2))*1.e6,compression_rmse_N=math.sqrt(np.mean((Z[i,j]-N[i,j])**2)),under_N=np.maximum(0,np.maximum(-N[i,j],0)-np.maximum(-Z[i,j],0)).mean())
  res.append(dict(load=j+1,critical1=i+1,before=metric(U0,N0),after=metric(U1,N1)))
 return dict(truth=truth,d=d,hit=(truth in [q['member1'] for q in out['suspects']]) if truth else None,validations=res)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('folder',type=Path);p.add_argument('--out',type=Path)
 a=p.parse_args();v=verify(a.folder)
 if a.out:save(a.out,v)
 else:print(json.dumps(v,ensure_ascii=False,indent=2,default=lambda q:q.tolist()))


