from core import *
import bcheck,btrial,bgrade
if __name__=='__main__':
 bcheck.validate()
 print('independent tests on all eight layouts complete')
 btrial.main()
 bgrade.grade()
