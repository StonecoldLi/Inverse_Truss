"""Sequential local jobs, not a scheduler. Existing sealed trials are verified."""
from plans import *
import subprocess
from evaluate import check
def job(k):
 r=OUT/'runs'/k
 if r.exists():
  check(r);assert (r/'summary.csv').exists();print(k,'already recorded');return
 with open(OUT/f'logs/{k}.log','w',encoding='utf8') as log:
  print(time.strftime('%H:%M:%S'),k,flush=True)
  subprocess.run([sys.executable,'-B','-u',str(DIR/'src/execute.py'),k],stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
 make()
 for a in sys.argv[1:]:
  if a in families:
   job('grid_'+a);verifygrid(a);job('val_'+a);job('levels_'+a)
  else:job(a)
