"""A1 and shared SVD. The 0b solve has a single coefficient vector per RHS."""
from fields import *

def sv(X):
    left,s,right=np.linalg.svd(X,full_matrices=False)
    return left,s,right,[int((s>s[0]*c).sum()) for c in cuts]

def project(X,T):
    # matrix with rows per load, columns per DOF
    L,s,_,ranks=sv(X)
    out=[]
    for n in ranks:
        out.append((T@L[:,:n])@L[:,:n].T)
    return out,ranks,s

def direct_head(x,G,F,Y):
    D=denominators(Y)
    for j,(X,y,d) in enumerate(zip(bases(G),Y,D)):
        off=offset(F,x,j)
        T=(y+off)/d[:,None]
        p,ranks,s=project(X,T)
        yield T,p,ranks,s,d,off

def joint(x,k,G,F,Y):
    b,A,_=o.matrix(x,k=k)
    U=G['U']
    X=[U,k[:,None]*(b[:,x['free']]@U),A[x['fixed']][:,x['free']]@U]
    D=np.array(denominators(Y)).T
    coefs=[]; rr=[];err=[]
    for i,d in enumerate(D):
        Xd=np.vstack([m/scale for m,scale in zip(X,d)])
        y=np.concatenate([Y[0][i]/d[0],Y[1][i]/d[1],(Y[2][i]+F[i,x['fixed']])/d[2]])
        L,s,V,ranks=sv(Xd)
        rr.append(ranks)
        coefs.append(V[:ranks[0]].T@((L[:,:ranks[0]].T@y)/s[:ranks[0]]))
        errs=[]
        for n in ranks:
            diff=y-L[:,:n]@(L[:,:n].T@y)
            errs.append([norm(v) for v in np.split(diff,[len(X[0]),len(X[0])+len(X[1])])])
        err.append(errs)
    P=o.recover(x,k,F,np.stack(coefs)@U.T)[0]
    return P,np.array(err),np.array(rr),np.stack(coefs)

def add_rows(dest,env,ctx,loads,x,k,F,Y,V):
    m,e=measure(x,k,F,Y,V)
    m.update(physical(x,Y,V,ctx,loads,env))
    dest.extend(dict(**ctx,load=c,**{z:v[i] for z,v in m.items()}) for i,c in enumerate(loads))
    return e

def a1():
    ext=external()
    results=[];actual=[];env=[]
    for t in dev:
        x,k,G,F,Y=data(t)
        eq=verify_truth(x,k,F,Y)
        parts=list(direct_head(x,G,F,Y))
        pa=[p[0]*d[:,None]-off for T,p,r,s,d,off in parts]
        ea=np.stack([[norm(T-a,axis=1) for a in p] for T,p,*other in parts],axis=-1).transpose(1,0,2)
        ranks=np.array([r for T,p,r,*other in parts])
        pb,eb,rb,coef=joint(x,k,G,F,Y)
        store('joint/'+t+'.npz',coeff=coef,loads=o.H)
        for arm,fields,errors in [('0a',pa,ea),('0b',pb,eb)]:
            oracle=old_errors(t,arm)
            for group,sl,loads in [('basis',slice(0,8),o.B),('combo',slice(8,38),o.C)]:
                ctx=dict(**info(t),group=group,arm=arm)
                yy=[y[sl] for y in Y]
                ref=errors[sl,0]
                ff=F[sl]
                if arm=='0a' and group=='combo' and ext:
                    ref=np.array([[float(ext[t,c]['projection_'+q+'_pct'])/100 for q in codes] for c in loads])
                start=len(results)
                e=add_rows(results,env,dict(**ctx,method='A1'),loads,x,k,ff,yy,[p[sl] for p in fields])
                close(e,ref)
                close(e,errors[sl,0])
                # Regenerate unrounded predictions only on development fields at old best steps.
                for si,s in enumerate(seeds):
                    step,w=W[arm,s]
                    pred=o.predict(G,w,ff,x,k)
                    act=add_rows(actual,env,dict(**ctx,method=arm+'H',seed=s,step=step),loads,x,k,ff,yy,pred)
                    close(act,oracle[si,sl,:3])
                    if arm=='0a':assert np.min(act-e)>-1e-9
                    else:assert np.min(np.mean(act**2-e**2,axis=1))>-1e-9
                for i,r in enumerate(results[start:]):
                    j=i+(8 if group=='combo' else 0)
                    reuse=arm=='0a' and group=='combo' and bool(ext)
                    r.update(source='p2_projection_900.csv' if reuse else '01_A1',FE_equil=eq[j],
                             E=ref[i].mean(),MS=np.mean(ref[i]**2),**dict(zip(codes,ref[i])),
                             actual_E=oracle[:,j,3].mean(),actual_MS=np.mean(oracle[:,j,:3]**2))
                    for h,q in enumerate(codes):
                        r['actual_'+q]=oracle[:,j,h].mean()
                        r['actual_MS_'+q]=np.mean(oracle[:,j,h]**2)
                        # For 0b these are trade-offs, not individual lower bounds.
                        if arm=='0a':r['impossible2_'+q]=int(ref[i,h]>.02)
                    for a,cut in enumerate(cuts):
                        suffix=f'_{cut:.0e}'
                        if arm=='0a':
                            for h,q in enumerate(codes):r['rank_'+q+suffix]=ranks[h,a]
                        else:r['rank_joint'+suffix]=rb[j,a]
                        r['MS'+suffix]=np.mean(errors[j,a]**2)
                        for h,q in enumerate(codes):r[q+suffix]=errors[j,a,h]
        print(t,flush=True)
    assert len(index(results,lambda r:(r['arm'],r['tag'],r['group'],r['load'])))==2280
    assert len(index(actual,lambda r:(r['arm'],r['seed'],r['tag'],r['group'],r['load'])))==6840
    table('projection.csv',results)
    table('actual.csv',actual)
    table('envelope_a1.csv',env)
    print('A1 complete',Counter(r['source'] for r in results))
if __name__=='__main__':a1()
