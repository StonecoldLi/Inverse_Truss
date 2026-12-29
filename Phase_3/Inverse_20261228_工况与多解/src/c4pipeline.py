"""Run the independent code smoke test, then locked C4 followed by evaluation."""
from c4trial import *
from c4grade import grade
import gc
if __name__=='__main__':
 for q in [True,False]:
  if q and '--skip-smoke'in sys.argv:continue
  issue(q)
  gc.collect();torch.cuda.empty_cache()
  grade(q)
  gc.collect();torch.cuda.empty_cache()

