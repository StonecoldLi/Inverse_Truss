"""Extra diagnostic outputs and a separate proposed corrected model; no truth reader.
Usage: python inspect_case.py grid --dest my_result
"""
import argparse, csv
from inverse import *
def triage(directory,dest):
    model=read(directory/'model.json')
    rows=csv_in(directory/'readings.csv')
    cal=read(directory/'calibration.json')
    s=Structure(model)
    out=infer(s,model,rows,cal)
    a,y=s.channels(rows)
    la=a.score(y,return_moments=False)
    m=len(a.rho);id1=np.arange(1,m+1)
    D0=a.s*a.lo;Dmax=a.s*a.hi
    mass=np.exp(la['logw']-la['log_norm'])
    # Detectability diagnostics relative to healthy alone, not a classification rule.
    def best_with_row(i,c):
        ref=a.T[i]*c
        b=a.T@ref
        cc=np.clip(b/np.where(a.s>0,a.s**2,1),a.lo,a.hi)
        dd=np.sum((a.T*cc[:,None]-ref)**2,1)
        dd[i]=np.inf
        v=dd.min()
        return {'d_min':np.sqrt(v),'alternatives1':(np.flatnonzero(dd<=v+1e-12*(1+v))+1).tolist()}
    q={'decision':out['decision'],'calibration_scope':cal['scope'],'channel_count':len(rows),'member_count':m,
       'nominal_weak_10':int((D0<2.4864748605).sum()),'nominal_weak_25':int((Dmax<2.4864748605).sum()),
       'exact_zero':int((a.s==0).sum()), 'issued':[],
       'meaning':'Distances in standard deviations. Weak flags compare one known 10% or 25% signal against zero at alpha=0.05, one-sided power 0.80. They are not an impossibility proof for a pooled rate.'}
    if out['alarm']:
        unresolved=next((j for j in la['groups'] if len(j)>3 or (len(j)>1 and not set(j)<=set(la['pre']))),None)
        if unresolved and len(la['pre'])<3:q['boundary_group_size']=len(unresolved)
        for u in out['suspects']:
            i=u['member1']-1
            c=u['estimate']/(1-u['estimate']*s.rho[i]) if u['estimate'] is not None else a.lo[i]
            q['issued'].append(dict(member1=i+1,D_healthy=a.s[i]*c,nearest_other=best_with_row(i,c),
               boundary=bool(abs(c-a.lo[i])<1e-10 or abs(c-a.hi[i])<1e-10),
               whitened_residual_rms=np.linalg.norm(y-c*a.T[i])/np.sqrt(y.size)))
    q['next_tests']=out['next_tests']
    q['write_member1']=out['write_member1']
    if out['write_member1']:
        i=out['write_member1']-1;EA=model['EA_N'][i];model['EA_N'][i]=EA*(1-out['d_write'])
        q.update(EA_before_N=EA,EA_after_N=model['EA_N'][i])
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/'prediction.json',out);save(dest/'diagnostics.json',q)
    save(dest/'proposed_model.json',model)
    with open(dest/'sensitivity.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['member1','start1','end1','role','redundancy','D0_10','D0_25','weak_10','weak_25'])
        for i in range(m):w.writerow([int(id1[i]),*(s.c[i]+1),s.role[i],1-s.rho[i],D0[i],Dmax[i],int(D0[i]<2.4864748605),int(Dmax[i]<2.4864748605)])
    print(out['decision'],out['write_member1'],dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--dest',required=True,type=Path)
    a=p.parse_args();triage(a.folder,a.dest)
