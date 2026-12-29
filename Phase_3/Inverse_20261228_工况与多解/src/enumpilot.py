from pilot import *
def main():
 g=100;m=stage(g);z=Design(m,10.,1.25,'XYZ')
 data=npz(R/'enum/enum_G100_P10_s1.25_XYZ_p2.npz')
 a=data.results
 q=np.unique(np.r_[np.argsort(-a[:,2])[:150],np.argsort(-a[:,3])[:150]])
 pool=[]
 def task(s,l,n,pop):
  row=dict(**z.asdict(s,l),origin='enum',**simulate(z,s,l,n,pop))
  pool.append(row);return row
 for k in q:
  i,j=a[k,:2].astype('i');s=np.searchsorted(m.nodes,data.stations[i]-1);l=np.searchsorted(m.nodes,data.loads[j]-1)
  task(s,l,12288,13)
 for r in sorted(pool,key=lambda x:-x['r3'])[:20]:
  task(*indices(m,r),75000,14)
 rec=sorted([v for v in pool if v['pop']==14],key=lambda x:-x['r3'])
 for r in rec[:5]:
  print(r);task(*indices(m,r),150000,15)
 main=max([v for v in pool if v['pop']==15],key=lambda x:x['r3'])
 print('best',main)
 dum(R/'enum/pilot.json',dict(main=main,trials=pool))
if __name__=='__main__':main()

