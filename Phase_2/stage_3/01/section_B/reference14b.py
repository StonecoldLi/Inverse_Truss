"""One C06 solve per locked design. Cached responses are never refactored on a rerun."""
from plan14b import HERE, C, Q, FAC, b, np, norm, sys, inputs, locked
sys.path.insert(0,str(C))
from fe43 import solve
from scipy.sparse.linalg import norm as snorm
import io, csv, gzip, json

LOCK = '1c3d6b6fb7cf209803cae1bfedf4e2587fa325398cf24bd7d9da41b3fd2d0477'

def gzrows(name,rows):
    fp = io.StringIO(newline='')
    w = csv.DictWriter(fp,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    b.save(HERE/name,gzip.compress(fp.getvalue().encode('utf-8-sig'),mtime=0))

def design(x0,ij,label):
    x = dict(x0,area_m2=x0['area_m2'].copy())
    x['area_m2'][ij] *= FAC[label]
    EA = x['E_Pa']*x['area_m2']
    k = EA/x['length_m']
    kH = b.o.state(dict(x,H__E=x['E_Pa'],H__A=x['area_m2']),'H')
    d = 1-k/kH
    assert np.isfinite(k).all() and k.min()>0 and not np.any(d)
    base = x0['E_Pa']*x0['area_m2']
    assert set(np.flatnonzero(EA!=base))==set(ij)
    assert abs(EA[ij].mean()/base[ij].mean()-1)<1e-14
    return x,k

def fe_path(t,label):
    return HERE/'fe'/f'{t}_{label}.npz'

def fe_read(t,label,x,k,F,ids):
    z = b.load(fe_path(t,label))
    for name,v in dict(**x,**ids,F=F,k=k).items():
        assert np.array_equal(z[name],v),name
    assert str(z['plan_sha'])==LOCK
    Y = [z[q] for q in Q]
    stats = json.loads(str(z['checks']))
    assert stats['spd']==stats['factorizations']==stats['rhs']==1
    assert all(v.shape==(1,n) and np.isfinite(v).all() for v,n in
               zip(Y,[len(x['free']),len(k),len(x['fixed'])]))
    YY,res = b.o.recover(x,k,F,Y[0])
    stats['ops_free'] = norm(res)/norm(F[:,x['free']])
    for q,ref,meas,floor in zip(Q,Y,YY,b.o.FLOOR):
        stats['ops_'+q] = b.check(meas,ref,q,floor=floor)
    assert stats['ops_free']<=1.e-10
    return Y, stats

def incremental(x,k1,k2,y1,y2):
    # At fixed force, check the equations of the response difference, no third solve.
    B,_,K1 = b.o.matrix(x,k=k1)
    _,_,K2 = b.o.matrix(x,k=k2)
    f,c = x['free'],x['fixed']
    du,dN,dR = [(v-u)[0] for u,v in zip(y1,y2)]
    rhs = -B[:,f].T@((k2-k1)*(B[:,f]@y1[0][0]))
    rhs2 = -(K2-K1)@y1[0][0]
    dN2 = k2*(B[:,f]@du)+(k2-k1)*(B[:,f]@y1[0][0])
    def residual(a,b):
        return norm(a-b)/max(norm(b),1e-12)
    err = dict(delta_rhs=residual(rhs2,rhs),delta_free=residual(K2@du,rhs),
               delta_N=residual(dN2,dN),delta_R=residual(B[:,c].T@dN,dR))
    assert max(err.values())<1e-7,err
    return dict(dKff_rel=snorm(K2-K1)/snorm(K1),rhs_N=norm(rhs),**err)

def main():
    assert b.sha(HERE/'plan.json')==LOCK
    roster = locked()
    cases,paired,members = [],[],[]
    nsolve = 0
    for r in roster:
        t = r['tag']
        x0,F,ids = inputs(t)
        ij = [r['row1_0'],r['row2_0']]
        A0,E,L = (x0[q] for q in ('area_m2','E_Pa','length_m'))
        k0 = A0*E/L
        pair = {}
        for label in FAC:
            x,k = design(x0,ij,label)
            path = fe_path(t,label)
            if not path.exists():
                Y,stab,errors = solve(x,F)
                nsolve += 1
                b.pack(path,**x,**ids,F=F,k=k,**Y,plan_sha=LOCK,
                       checks=json.dumps(dict(**stab,**errors[0]),allow_nan=False))
            y,a = fe_read(t,label,x,k,F,ids)
            assert b.digest(F[0])==r['force_C06']
            pair[label] = x,k,y
            cases.append(dict(tag=t,setting=label,force_sha=r['force_C06'],Fc_N=r['Fc_N'],
                        k_sha=b.digest(k),kH_sha=b.digest(b.o.state(dict(x,H__A=x['area_m2'],H__E=E),'H')),
                        max_abs_d=0.,mean_EA_pair_N=(E*x['area_m2'])[ij].mean(),
                        mean_EA_N=(E*x['area_m2']).mean(),mean_k_N_m=k.mean(),
                        FE_u_m=norm(y[0]),FE_N_N=norm(y[1]),FE_R_N=norm(y[2]),**a,
                        file=path.relative_to(HERE).as_posix(),sha256=b.sha(path)))
        x1,k1,y1 = pair['LH']
        x2,k2,y2 = pair['HL']
        assert np.array_equal(x1['area_m2'][ij],x2['area_m2'][ij[::-1]])
        assert (x1['area_m2']*E)[ij].mean()==(x2['area_m2']*E)[ij].mean()
        assert set(np.flatnonzero(k1!=k2))==set(ij)
        paired.append(dict(tag=t,changed_k=len(ij),same_length=int(L[ij[0]]==L[ij[1]]),
                           mean_k_change_rel=k2.mean()/k1.mean()-1,
                           **incremental(x0,k1,k2,y1,y2)))
        for i,(a,c) in enumerate(x0['connectivity']):
            members.append(dict(tag=t,row0=i,id=ids['member_ids'][i],role=x0['member_role'][i],
                           start=ids['node_ids'][a],end=ids['node_ids'][c],swapped=int(i in ij),
                           E_Pa=E[i],L_m=L[i],A0_m2=A0[i],k0_N_m=k0[i],
                           A_LH_m2=x1['area_m2'][i],A_HL_m2=x2['area_m2'][i],
                           k_LH_N_m=k1[i],k_HL_N_m=k2[i],ratio_LH=k1[i]/k1.mean(),ratio_HL=k2[i]/k2.mean(),
                           N_LH_N=y1[1][0,i],N_HL_N=y2[1][0,i],dN_N=y2[1][0,i]-y1[1][0,i]))
    b.table(HERE/'mechanics.csv',cases)
    b.table(HERE/'increment_checks.csv',paired)
    gzrows('members.csv.gz',members)
    print('NEW factorizations',nsolve,'FE keys',len(cases),'pairs',len(paired),'members',len(members))
    print('max residuals',{k:max(r[k] for r in paired) for k in paired[0] if k.startswith('delta')})

if __name__=='__main__':
    main()
