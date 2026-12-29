"""Full-station enumeration leaves about 0.1% of the cylindrical G25 4-load sets at zero correlation.
Certify simultaneous station requirements for exactly those not yet excluded in the dense enumeration.
"""
from grid_twoload import *
def main():
 dest=K/'B29_bound';dest.mkdir(exist_ok=True)
 g=25;k=4;e=0.
 a=setup(g);h=majorants(a)
 L0=np.load(R/'G25_k4_e0_possible.npy',allow_pickle=False)
 other=pick(rows(ROOT/'结果/B25_bound.csv'),g=g,k=k,eta=e)
 p0=int(other['necessary'])
 p,cn,hit=front(a,h,e,L0,p0,36)
 f=dest/'G25_k4_eta0.npz'
 store(f,stations=p,g=g,eta=e,loads=L0.astype(np.int16),slopes=h.q,codes=cn)
 row=dict(g=g,k=k,r=16,eta=e,grid=GRID,bins=BINS,levels=LEVELS,lam=a.lam,retained=len(L0),
         previous=p0,excluded_through=p,necessary=p+1,worst_retained=hit,file='B29_bound/'+f.name,sha256=digest(f))
 print(g,e,p0,p+1,hit,flush=True)
 tab(T/'B29_four.csv',[row])
if __name__=='__main__':main()
