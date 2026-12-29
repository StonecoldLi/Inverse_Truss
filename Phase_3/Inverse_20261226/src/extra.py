from plans import *
if __name__=='__main__':
 from batch import job
 spec={a+str(p):dict(arm=a,pct=p) for a in ('R','TYplus','REPEAT') for p in (35,55,70,85,100)}
 save('more',604,families['cyl'],30000,spec,primary=list(spec))
 job('more')
