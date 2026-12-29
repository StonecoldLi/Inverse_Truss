from robust_probe import *
def study(id0,sigma=1.375):
 orig=pick(J(L/'B12.json')['designs'],key=f'B12_{id0:03}')
 z=setting(adapted(orig,sigma));z.noise_width=9;sim=Reduced(z)
 p=dict(pop=2221,n0=135000,n2=125000);u=['clean','drift']
 key=orig['key'];end=1.375
 def evaluate_sigma(sc,part,x):
  v=setting(adapted(orig,x));v.noise_width=9
  t=cases(v,p['n'+str(part)],p['pop'],sc,part)
  m=cat([sim.solve(y*v.delta/z.delta,f)for y,f in obs(v,t,p['pop'],part,1024)])
  return m['score'],(m['pre']==t.i[:,None]+1).any(1)
 cuts={sc:evaluate_sigma(sc,0,end)[0]for sc in u}
 lines=[]
 for pos in [0.,.4,.8,1.]:
  beta=end*(1.25/end/math.sqrt(1.7))**(1-pos)
  w={sc:evaluate_sigma(sc,2,beta) for sc in u}
  for a in [.953,.954,.955]:
   th=max(np.quantile(c,a,method='higher')for c in cuts.values())
   n={sc:np.mean((v>th)&ix)for sc,(v,ix)in w.items()}
   lines.append(dict(key=key,assumed=sigma,qt=a,at=pos,threshold=th,**n))
  print(key,sigma,pos,[round(min(r['clean'],r['drift']),5)for r in lines[-3:]],flush=True)
 return lines
if __name__=='__main__':
 data=[]
 for k in [1,2]:
  for a in [1.375,1.25,1.55]:
   data+=study(k,a);tab(K/'B14_区间试算.csv',data)
