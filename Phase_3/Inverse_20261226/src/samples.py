from streams import *
from loads import validation
from evaluate import one
sys.path.insert(0,str(DIR/'toolkit'))
from inverse import Structure,fingerprint,infer
from validate_case import verify
def nominal(M):
 return dict(units='m,N,Pa',positive_Z='up',xyz_m=M.x.tolist(),ends1=(M.c+1).tolist(),EA_N=(M.E*M.A).tolist(),roles=M.role.tolist(),free_dof0=M.free.tolist(),forces_N={l:v.tolist() for l,v in zip(M.load,M.F.T)})
def sample(g,row,case):
 r=OUT/'runs'/('policy' if g<100 else 'policyT');M=model(g)
 z=one(r,g,'B');c=config(M,{});model0=nominal(M);s=Structure(model0)
 dr=OUT/'toolkit'/case;dr.mkdir(exist_ok=True)
 plan=readj(r/'start.json')['plan'];t=z.y.t[row];d=z.y.d[row]
 U,N=s.response(M.F[:,:2],int(t+1) if d else None,d)
 e=replay(M,c,plan,row,t,d)*c.sig[None,None,:]
 pair=np.stack([M.U[c.rows,:2].T,U[c.rows].T])+e
 rows=[dict(load=M.load[l],kind='node',id1=M.free[i]//3+1,axis='XYZ'[M.free[i]%3],unit='um',sd_frame=1.25,healthy=pair[0,l,m]*1e6,current=pair[1,l,m]*1e6) for l in range(2) for m,i in enumerate(c.rows)]
 tab(dr/'readings.csv',rows);dump(dr/'model.json',model0)
 cuts=readj(r/'cuts.json');cal=dict(fingerprint=fingerprint(model0,rows),alarm=cuts['B_960']['tau'],strict=cuts['B_995']['tau'],n=cuts['B_960']['n'],scope=r.name+' family mixture; fixed two loads XYZ35')
 dump(dr/'calibration.json',cal)
 y=infer(s,model0,readt(dr/'readings.csv'),cal);dump(dr/'prediction.json',y)
 assert abs(y['score']-z.a.score[row])<1.e-5 and [a['member1'] for a in y['suspects']]==[i for i in z.o.issued[row] if i>0]
 assert abs(y['d_write']-z.o.dwrite[row]*z.o.strict[row])<1.e-7
 new=validation(M);dump(dr/'evaluation_only.json',dict(g=g,row=row,token=int(z.y.token[row]),member1=t+1,d=d,new_loads_N=new.F))
 out=verify(dr);dump(dr/'verification.json',out)
 a=np.load(r/f'validation{g}.npz')['R'][row]
 maxerr=0
 for j,k in enumerate(out['validations']):
  for name,idx in [('before',0),('after',2)]:
   maxerr=max(maxerr,np.max(abs(np.array(list(k[name].values()))-a[idx,j,:3])))
 assert maxerr<1.e-5,maxerr
 print(case,'score',y['score'],'max error',maxerr,'next',y['next_tests'])
 return dict(case=case,graph=g,row=row,score=y['score'],error=maxerr,solver_err=abs(y['score']-z.a.score[row]),n=int(y['readings']))
def run():
 main=[(25,0,'grid'),(25,672,'reversal'),(100,161,'truss')]
 g=25;r=OUT/'runs/policy';z=one(r,25,'B')
 # The first damaged alert inside the grey window and first undisturbed, unalarmed control.
 main.extend([(25,int(np.flatnonzero(z.D&z.o.alarm&~z.o.strict)[0]),'defer'),(25,int(np.flatnonzero(z.H&~z.o.alarm)[0]),'healthy')])
 tab(OUT/'audit/sample_replay.csv',[sample(*args) for args in main])
if __name__=='__main__':run()

