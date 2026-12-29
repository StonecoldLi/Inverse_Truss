"""Compare raw and derived channel budgets using the covariance of shared readings."""
from common import *
from lab_fem import bars,cand,top
from itertools import combinations
from scipy.stats import norm
def main():
    # Node signal in micrometres. Coordinates are increments from a paired baseline at the same virtual load.
    x=np.loadtxt(R/'labu.txt').reshape(19,9,24,2)
    x=(x[:,:,:23]-x[0:1,:,:23])*1e6
    names=[f'Z{i}' for i in [18,14,10,6,2]]+[f'L{i}' for i in cand]+[f'B{i}' for i in cand]
    B=np.zeros((11,23,2))
    for j,i in enumerate([18,14,10,6,2]):B[j,i-1,1]=1.
    for j,e in enumerate(cand):
        i,k=bars[e]
        B[5+j,i-1,0]=-1.;B[5+j,k-1,0]=1.
        B[8+j,[i-1,k-1],1]=-.5;B[8+j,20+j,1]=1.
    A=B.reshape(11,-1);Y=x.reshape(19,9,-1)@A.T
    p=read(R/'lab_static_um.csv')
    y=np.array([[float(row[k])for k in list(row)[5:]] for row in p]).reshape(19,9,11)
    assert np.allclose(Y,y)
    cost=[];rows=[];pairs=np.array(list(combinations(range(9),2)))
    # Vary primitive reading budget. A local gauge directly outputting one derived measurement
    # belongs to the separate equal-derived-channel experiment.
    subsets=[];W=[]
    for m in range(1,6):
        for c in combinations(range(11),m):
            H=A[list(c)];w=np.zeros((11,11));w[np.ix_(c,c)]=np.linalg.inv(H@H.T)
            W.append(w.ravel());subsets.append(c);cost.append(np.sum(np.any(H!=0,axis=0)))
    W=np.array(W);cost=np.asarray(cost)
    for key,ids in [('high',np.arange(0,19,3)),('all',np.arange(19))]:
        i,j=[ids[k] for k in np.triu_indices(len(ids),1)]
        diff=Y[i]-Y[j]
        D=(diff[:,:,:,None]*diff[:,:,None,:]).reshape(len(i),9,121)@W.T
        minimum=np.array([(D[:,a]+D[:,b]).min(0) for a,b in pairs])
        for cap in [5,6,7,8,9,10,11]:
            masked=np.where(cost[None,:]<=cap,minimum,-np.inf);t,s=np.unravel_index(masked.argmax(),masked.shape)
            a,b=pairs[t];pair=np.argmin(D[:,a,s]+D[:,b,s])
            rows.append(dict(levels=key,raw_cap=cap,used=cost[s],selection='|'.join(names[k]for k in subsets[s]),load_a=top[a+1],load_b=top[b+1],sep=np.sqrt(minimum[t,s]),i=i[pair],j=j[pair],pair95_sigma=np.sqrt(minimum[t,s])/(2*np.sqrt(2)*norm.ppf(.95))))
        print(key,[(q['raw_cap'],q['selection'],q['load_a'],q['load_b'],round(q['sep'],4))for q in rows if q['levels']==key])
    save('raw_budget.csv',rows)
if __name__=='__main__':main()
