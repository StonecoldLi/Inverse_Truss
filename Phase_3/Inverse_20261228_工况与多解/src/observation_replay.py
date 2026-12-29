"""Diagnose BLAS thread sensitivity of C4 input regeneration. Never modify frozen decisions."""
import sys,os,subprocess,tempfile
from pathlib import Path
import json,hashlib
def worker(base,cpu):
 from c3trial import prepare3,observe,hash_input,J,L,R,npz
 import numpy as np
 z=prepare3(9);cfg=J(L/'C4.json');records=[]
 for label in cfg['conditions']:
  for part in ['cal','test']:
   y,b=observe(z,cfg,label,part)
   f=R/f'observed/C4/{label}_{part}.npz'
   key=label+'_'+part
   actual=hash_input(y,b);expected=npz(f).digest.item()
   if cpu==3:
    assert actual==expected,(label,part,actual,expected)
    np.save(base/(key+'_y.npy'),y);np.save(base/(key+'_b.npy'),b)
   else:
    yy=np.load(base/(key+'_y.npy'),mmap_mode='r')
    bb=np.load(base/(key+'_b.npy'),mmap_mode='r')
    ey=float(np.max(abs(y-yy)));eb=float(np.max(abs(b-bb)))
    assert ey<1.e-8 and eb<1.e-8,(label,part,ey,eb)
    records.append(dict(scenario=label,phase=part,n=len(y),reference3=expected,check2=actual,identical=int(actual==expected),ndiff_y=int((y!=yy).sum()),max_abs_y=ey,max_abs_aux=eb))
    del yy,bb
   print(cpu,label,part,actual==expected,flush=True)
 if cpu==2:
  from core import K,tab
  tab(K/'C4_线程复核.csv',records)
if __name__=='__main__':
 if len(sys.argv)>1:worker(Path(sys.argv[1]),int(sys.argv[2]))
 else:
  with tempfile.TemporaryDirectory()as dirname:
   for k in [3,2]:
    env=os.environ.copy()
    env.update(P3_DEVICE='cpu',P3_CPU=str(k),OPENBLAS_NUM_THREADS=str(k),MKL_NUM_THREADS=str(k),OMP_NUM_THREADS=str(k))
    subprocess.run([sys.executable,'-B','-u',__file__,dirname,str(k)],env=env,check=True)

