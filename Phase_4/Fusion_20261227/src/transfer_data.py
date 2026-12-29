"""Conditional transfer to eleven other Phase 2 *development* structures.
Only main_x inputs, no locked data or damage labels. The load ratios are hypotheses.
"""
from common import *
import sys,gc,time
G=ROOT/'Phase_3/stage_1/T05b'
dev=ROOT/'Phase_2/stage_2/02/learning/dev'
sys.path.insert(0,str(ROOT/'Phase_2/stage_4_followup'));import model_io as p2
sys.path.insert(0,str(G));import beam5
TAGS=sorted(v.parent.name for v in dev.glob('*/main_x.npz') if ('S1' in v.parent.name or 'S3_01' in v.parent.name or 'S5_01' in v.parent.name) and v.parent.name!='dev_C2_S1_01')
TAGS.sort(key=lambda x:x.split('_')[2]);assert len(TAGS)==11
DIR=W/'transfer';DIR.mkdir(exist_ok=True)
def assemble(tag):
    p=dev/tag/'main_x.npz'
    with np.load(p)as a:
        keys=['H__direct_combo__C06_F','H__basis__W+X_F','H__basis__S_half_F','H__reconstructed_combo__C11_F','H__basis__W-X_F']
        x={s:a[s]for s in ['xyz_m','connectivity','E_Pa','area_m2','free','fixed','length_m','member_role']}
        f=np.array([a[s].ravel()for s in keys])
        D=a['outer_diameter_m'];wall=a['wall_m'];nu=a['nu'];ids=a['member_ids'].astype(int)
    fe=p2.LinearFE(x)
    u,N,reac=fe.solve(f)
    ell=x['length_m'];E=x['E_Pa'];A=x['area_m2']
    I=np.pi/64*(D**4-(D-2*wall)**4)
    assert max(abs(A-np.pi/4*(D**2-(D-2*wall)**2)))<1e-12
    beta=abs(N*ell**2/(np.pi**2*E*I)).max()
    eps=abs(N/(E*A)).max()
    scale=min(1.,.09/beta,.00018/eps)
    u*=scale;N*=scale
    b=fe.B
    h=np.empty((b.shape[1],b.shape[0]))
    for j in range(0,len(ell),64):h[:,j:j+64]=fe.lu.solve(b[j:j+64].toarray().T)
    comp=b.multiply(h.T).sum(1).A.ravel()
    rho=fe.k*comp
    assert np.max(rho)<1.0000001 and rho.min()>0
    ok=np.flatnonzero(rho<1.-1e-7)
    rest=(1/comp-fe.k)[ok]
    T=h[:,ok]/comp[ok];del h
    J=b@T
    assert np.max(abs(J[ok,np.arange(len(ok))]-1.))<1e-9
    free=x['free'];zz=np.flatnonzero(free%3==2)
    sig=np.maximum(.01,5*np.sqrt((u[:2,zz]**2).mean(1)))
    x0=(N/fe.k).T*1.e3
    members=[dict(L=ell[k],A=A[k],E=E[k],D=D[k],I=I[k],nu=nu[k])for k in ok]
    meta=dict(graph=tag,input_sha=sha(p),nnode=len(x['xyz_m']),free=len(free),nz=len(zz),n=len(ell),n_active=len(ok),omitted='|'.join(map(str,ids[rho>=1.-1e-7])),scale=scale,rank=np.linalg.matrix_rank(f),max_beta_input=beta,max_abs_strain_input=eps,sd1_mm=sig[0],sd2_mm=sig[1],balance_N=np.max(abs(b.T@N.T-f[:,free].T*scale)),rho_min=min(rho),rho_max=max(rho))
    assert meta['balance_N']<1e-5
    return dict(meta=meta,src=members,T=T,Jall=J,k=fe.k,rest=rest,ids=ids[ok],ok=ok,B=b,x=x0[ok,:2],N=N[:,ok].T,sigma=sig,zz=zz,length=ell[ok])
def build(tag):
    g=assemble(tag);meta=dict(g['meta'])
    print(tag,'scaled',meta['scale'],'admitted',meta['n_active'],flush=True)
    ss=time.time();stuff={}
    for key,d,r in [('template',(0.,.10,.25),(0.,.001,.002,.005,.01,.02)),('test',(0.,.125,.21),(0.,.00135,.0027,.0055,.011,.016))]:
        beam5._DS5=d;beam5._RS5=r
        obj=beam5.compute(g['src'],g['N'],g['rest'],[1.])
        meta.update({key+'_'+name:v for name,v in dict(total=obj['valid'].size,n_ok=int(obj['valid'].sum()),max_resid=obj['residual'].max(),max_imbalance_N=obj['eq_N'].max(),max_sd=obj['err_sd'].max(),max_strain=obj['peak'].max(),min_stability=obj['stability'].min()).items()})
        print(tag,key,obj['valid'].size,int(obj['valid'].sum()),round(time.time()-ss,1),flush=True)
        for k in ['dx_mm','mid_mm','mean_ue']:
            stuff[key+'_'+k]=obj[k][...,0].copy()
        assert np.max(abs(stuff[key+'_dx_mm'][:,0,0,:2]-g['x']))<1e-8
        assert np.max(abs(obj['reaction_N'][...,0]-g['N'][:,None,None,:]+(stuff[key+'_dx_mm']-stuff[key+'_dx_mm'][:,0:1,0:1,:])*g['rest'][:,None,None,None]*1.e-3))<1.e-5
        del obj
    valid=all(meta[k+'_total']==meta[k+'_n_ok']for k in ('test','template'))
    meta['valid']=int(valid)
    np.savez_compressed(DIR/(tag+'.npz'),**stuff,ids=g['ids'],meta=json.dumps(meta,default=lambda v:v.tolist(),allow_nan=False))
    return meta
if __name__=='__main__':
    rows=[]
    for tag in TAGS:
        p=DIR/(tag+'.npz')
        if '--reuse' in sys.argv and p.exists():
            m=json.loads(str(np.load(p)['meta']))
            assert m['input_sha']==sha(dev/tag/'main_x.npz')
        else:m=build(tag)
        rows.append(m);save('transfer_qa.csv',rows)
        gc.collect()

