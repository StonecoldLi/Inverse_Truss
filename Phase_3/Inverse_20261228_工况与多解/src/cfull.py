import cgrade,ctrial
from core import *
if __name__=='__main__':
 for g in [int(x)for x in sys.argv[1:]]or[100,35]:
  ctrial.main([g])
  cgrade.grade(g)

