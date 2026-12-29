"""Exploratory repeat-background selection, with disjoint node sets for design."""
from window_curve import *
def run():
    original=read(R/'window_ordinates.csv');raw=read(R/'window_injected_ordinates.csv')
    cols=lambda x:np.array([float(x[f'z{k+1}'])for k in range(16)])
    D={(r['epoch'],int(r['edge'])):cols(r)for r in original}
    edges={int(t['edge']):{int(t['i']),int(t['j'])}for t in read(R/'chords.csv') if t['admit']=='1' and np.isfinite(float(t['L22']))}
    keys=sorted(edges);test=sorted(j for t,j in D if t=='24')
    B=np.array([D['23',j]-D['22',j]for j in keys])
    C=B-B@X@np.linalg.pinv(X)
    full=[]
    select=[]
    for n in range(4,17):
        p=np.array(list(combinations(range(16),n)));b=X[p];Y=S[p]
        clean=Y-b@(np.linalg.pinv(b)@Y)
        A=np.linalg.pinv(np.c_[X,S][p])[:,2:,:]
        W=np.zeros((len(p),2,16));W[np.arange(len(p))[:,None],:,p]=A.transpose(0,2,1)
        assert np.max(abs(W@S-np.eye(2)))<1e-9 and np.max(abs(W@X))<1e-9
        fixed=int(np.linalg.svd(clean,compute_uv=False)[:,-1].argmax())
        for j in test:
            tr=np.array([not edges[e].intersection(edges[j]) for e in keys])
            cv=(~tr)&(np.array(keys)!=j)
            assert tr.sum()>=5 and cv.sum()>=3 and not np.any(tr&cv)
            mat=C[tr].T@C[tr]/tr.sum()
            shrunk=.5*(mat+np.eye(16)*np.trace(mat)/16)
            loss=np.linalg.eigvalsh((W@shrunk)@W.transpose(0,2,1))[:,1]
            opt=loss.argmin()
            for method,r in [('white',fixed),('background',opt)]:
                M=W[r];d0=np.linalg.norm(B@M.T,axis=1)
                dz=np.linalg.norm(M@(D['24',j]-D['22',j]))
                select.append(dict(n=n,edge=j,method=method,windows='|'.join(map(str,p[r]+1)),train='|'.join(map(str,np.asarray(keys)[tr])),cal='|'.join(map(str,np.asarray(keys)[cv])),sd=np.sqrt(loss[r]),cutoff_full=max(d0),cutoff_partial=max(d0[cv]),natural=dz))
                for name,tau in [('full',max(d0)),('separate',max(d0[cv]))]:
                    for den in [1000,3000]:
                        q=[row for row in raw if int(row['edge'])==j and int(row['den'])==den and row['kind'] in ['B1','B2']]
                        v=np.array([cols(t)-D['22',j]for t in q])@M.T
                        det=np.linalg.norm(v,axis=1)>tau
                        truth=np.array([t['kind']=='B2'for t in q],int)
                        choose=np.argmax(abs(v),axis=1)
                        ok=(choose==truth)&(v[np.arange(len(q)),truth]*[int(t['sign'])for t in q]>0)
                        full.append(dict(n=n,method=method,edge=j,den=den,threshold=name,tau=tau,natural=int(dz>tau),num=len(q),detect=det.sum(),right=(ok&det).sum()))
    save('background_layouts.csv',select);save('background_trials.csv',full)
    from collections import defaultdict
    groups=defaultdict(list)
    for q in full:groups[q['method'],q['n'],q['threshold'],q['den']].append(q)
    out=[]
    for (name,n,threshold,den),v in groups.items():
        agg=dict(n=n,method=name,threshold=threshold,den=den,tau_median=np.median([q['tau']for q in v]),**{k:sum(t[k]for t in v) for k in ['natural','num','detect','right']})
        out.append(agg)
    save('background_summary.csv',out)
    for n in range(4,17):print(n,[(v['right'],v['natural'])for v in out if v['n']==n and v['den']==1000])
if __name__=='__main__':run()

