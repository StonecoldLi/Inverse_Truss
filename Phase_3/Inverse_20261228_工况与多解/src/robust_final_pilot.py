from robust_batch import *
if __name__=='__main__':
 t=time.perf_counter();data=[]
 high=sorted(rows(K/'B14_载序筛选.csv'),key=lambda a:-float(a['after']))[:4]
 ids=list(dict.fromkeys([0,1]+[int(u['j'])for u in high]));print(ids)
 for j in ids:
  v=J(R/'b14_order.json')[j]
  p=dict(pop=2223,n0=75000,n1=40000,n2=95000)
  f=SixTest(v)
  bc=[f.evaluate(p,s,0,1.)for s in ('clean','drift','support')]
  score=lambda a,b,c:adjusted(a['score'],a['norm'],b,c)
  for pos in [1.,.65,0.]:
   H=f.evaluate(p,'drift',1,pos)
   D0=f.evaluate(p,'drift',2,pos)
   ii=cases(f.z,p['n2'],p['pop'],'drift',2).i
   maybe=(D0['pre']==ii[:,None]+1).any(1)
   for c,b in [(44,.05),(42,.055),(40,.07),(44,.06),(46,.045),(46,.055)]:
    cut=max(float(np.quantile(score(t0,b,c),.9535,method='higher'))for t0 in bc)
    hit=np.mean(maybe&(score(D0,b,c)>cut));fa=np.mean(score(H,b,c)>cut)
    data.append(dict(j=j,at=pos,c=c,b=b,threshold=cut,hit=hit,fa=fa))
   print('try',j,pos,np.round([q['hit']for q in data[-6:]],4),np.round([q['fa']for q in data[-6:]],4),round(time.perf_counter()-t,1),flush=True)
  tab(K/'B14_载序试算.csv',data)
