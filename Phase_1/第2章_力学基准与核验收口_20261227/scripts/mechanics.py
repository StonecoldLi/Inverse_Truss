"""Static truss verification, all values in m, N, Pa, kg, K. No archive imports."""
import os
for var in 'OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS NUMEXPR_NUM_THREADS'.split():
    os.environ[var]='1'
import numpy as np
from numpy.linalg import norm
from scipy.sparse import csr_matrix, diags, coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import ndtri
import json, hashlib, csv, io, math
from pathlib import Path
from types import SimpleNamespace as NS
from collections import Counter
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
P1=ROOT/'Phase_1/probes'
A=P1/'p1_a3a_multiload_schema'
B=P1/'p1_a3b_mst_reconcile/_batch_preflight'
C=ROOT/'Phase_2/stage_4_followup/05_software'
I=ROOT/'Phase_3/Inverse_20261226'
G=ROOT/'Phase_3/stage_1/T03-A/registry'
USRP=ROOT/'stage_3/3D_SpatialStructures/phase2/results/pilot/gr1_01/gr1_01_h/usrp.json'
CT=ndtri(.95)+ndtri(.8)
SIG=np.sqrt(2.)*1.25e-6
SOURCES=set()
def use(file):
    f=Path(file)
    if not f.is_relative_to(HERE):SOURCES.add(f)
    assert f.is_file(),f
    return f
def rd(f):return json.loads(use(f).read_text(encoding='utf-8-sig'))
def rows(f):
    with use(f).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def npz(f):
    with np.load(use(f),allow_pickle=False) as a:return NS(**dict(a))
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as a:
        for b in iter(lambda:a.read(2**20),b''):h.update(b)
    return h.hexdigest()
def rel(v,w,floor=1e-12):return float(norm(v-w)/max(norm(w),floor))
def normal(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise ValueError(type(v))
def render_json(x):return json.dumps(x,ensure_ascii=False,default=normal,allow_nan=False,indent=2)+'\n'
def render_csv(rows):
    rows=list(rows);st=io.StringIO(newline='')
    w=csv.DictWriter(st,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return '\ufeff'+st.getvalue()
class Truss:
    """Explicit incidence matrix B has members in rows, full node DOFs in columns."""
    def __init__(s,ids,x,conn,fix,E,A,F,role=None,density=None):
        s.ids=np.array(ids,dtype=int);s.ix={n:i for i,n in enumerate(s.ids)}
        s.x=np.array(x,float);s.c=np.array(conn,int);s.m=len(s.c)
        s.fixed=np.sort(np.array(fix,int));s.free=np.setdiff1d(np.arange(s.x.size),s.fixed)
        s.E=np.array(E,float);s.A=np.array(A,float);s.F=np.array(F,float);s.role=np.array(role)
        assert len(set(s.fixed))==len(s.fixed) and len(s.ix)==len(s.ids) and s.F.shape[0]==s.x.size
        assert s.c.min()>=0 and s.c.max()<len(s.ids) and len({tuple(sorted(z)) for z in s.c})==s.m
        dif=s.x[s.c[:,1]]-s.x[s.c[:,0]];s.L=norm(dif,axis=1);n=dif/s.L[:,None]
        s.k=s.E*s.A/s.L
        assert np.all(s.k>0) and np.all(np.isfinite(s.F)) and s.F.dtype==np.float64
        s.mass=s.L*s.A*np.array(7850. if density is None else density)
        s.B=csr_matrix((np.c_[-n,n].ravel(),(np.repeat(np.arange(s.m),6),(3*s.c[:,:,None]+np.arange(3)).ravel())),shape=(s.m,s.x.size))
        s.Bf=s.B[:,s.free]
        s.K=(s.Bf.T@diags(s.k)@s.Bf).tocsc();s.lu=splu(s.K)
        s.U=s.lu.solve(s.F[s.free]);s.N=s.k[:,None]*(s.Bf@s.U)
        s.R=(s.B.T@s.N-s.F)[s.fixed]
        s.V=s.lu.solve(s.Bf.T.toarray())
        s.rho=s.k*np.asarray(s.Bf.multiply(s.V.T).sum(1)).ravel()
        s.z=np.flatnonzero(s.free%3==2)
        assert abs(s.rho.sum()-len(s.free))<2.e-8
        assert min(s.rho)>-1e-9 and max(s.rho)<1+1e-9
        assert rel(s.K@s.U,s.F[s.free])<1e-9
    def idx(s,n,j=0):return 3*s.ix[n]+j
    def row(s,n,j=0):return int(np.flatnonzero(s.free==s.idx(n,j))[0])
    def dof(s,r):
        j=s.free[r]
        return str(s.ids[j//3])+'-'+'XYZ'[j%3]
    def direct(s,F=None,i=-1,d=0.,alphaT=None,spr=None):
        """Reassemble K from scratch, including temperature eigenstrain and ground spring."""
        F=s.F.copy() if F is None else np.array(F,float).reshape(s.x.size,-1)
        k=s.k.copy()
        if i>=0:k[i]*=1-d
        ext=np.zeros((s.m,1)) if alphaT is None else (s.L*np.asarray(alphaT))[:,None]
        K=s.B.T@diags(k)@s.B; free=s.free
        if spr is not None:
            row,ks=spr
            assert row in s.fixed
            K=K+coo_matrix(([ks],([row],[row])),shape=K.shape)
            free=np.sort(np.r_[free,row])
        U=np.zeros_like(F)
        U[free]=splu(K[free][:,free].tocsc()).solve((F+s.B.T@(k[:,None]*ext))[free])
        N=k[:,None]*(s.B@U-ext)
        R=s.B.T@N-F
        if spr is not None:assert norm(R[row]+ks*U[row])<1.e-4
        assert np.abs(R[s.free]).max()<2e-4
        return U,N,R[s.fixed]
    def template(s,sel,L=1):
        return np.vstack([s.V[sel]*s.N[:,l] for l in range(L)])
    def loss(s,i,d,sel,L=1):
        return s.template(sel,L)[:,i]*d/(1-s.rho[i]*d)
def pilot():
    a=rd(USRP)['input_view']['model']
    ids=[n['id'] for n in a['nodes']];x=[n['xyz_m'] for n in a['nodes']]
    bars=sorted(a['elements'],key=lambda b:b['member_id'])
    assert [b['member_id'] for b in bars]==list(range(1,86))
    fix=[3*ids.index(q['node'])+np.argmax(q['axis']) for q in a['restraints']]
    assert all(sum(abs(z) for z in q['axis'])==1 for q in a['restraints'])
    conn=[[ids.index(i) for i in b['nodes']] for b in bars]
    f=np.zeros((3*len(ids),3))
    for l,case in enumerate(a['load_cases']):
        for t in case['actions']:
            j=3*ids.index(t['node']);f[j:j+3,l]+=t['force_n']
    prop=lambda k:[b['nominal'][k] for b in bars]
    return Truss(ids,x,conn,fix,prop('young_pa'),prop('area_m2'),f,density=prop('density_kg_m3'))
def base(name):
    r=rd(A/(name+'.json'));a=r['model']
    ids=[n['id'] for n in a['nodes']];x=[n['xyz_m'] for n in a['nodes']];bars=a['members']
    fix=[3*ids.index(q['node'])+'XYZ'.index(q['dof'][1]) for q in a['restraints']]
    conn=[[ids.index(i) for i in b['endpoints']] for b in bars]
    f=np.zeros((len(ids)*3,7))
    for l,case in enumerate(r['physics']['basis']):
        for t in case['loads']:
            j=3*ids.index(t['node'])+'XYZ'.index(t['dof'][1]);f[j,l]+=t['force_n']
    prop=lambda k:[b[k] for b in bars]
    s=Truss(ids,x,conn,fix,prop('nominal_modulus'),prop('nominal_area'),f,prop('role'),prop('density'))
    s.mid=prop('id');s.gravity=r['provenance']['gravity_m_s2']
    s.C=np.array([c['coefficients'] for c in r['physics']['combinations']])
    assert s.gravity==9.80665 and np.linalg.matrix_rank(s.C)==np.linalg.matrix_rank(s.F[s.free])==7
    assert list(s.C[5])==[1,.75,.45,0,0,0,0] and [q['includes_self_weight'] for q in r['physics']['basis']]==[True]+6*[False]
    return s
def g25():
    a=npz(G/'25.npz');b=npz(I/'models/g25.npz')
    f=a.force.reshape(2,-1).T
    assert np.array_equal(f[a.free],b.F[:,:2])
    assert np.array_equal(a.node_ids.astype(int),np.arange(1,138)) and np.array_equal(a.member_ids.astype(int),np.arange(1,481))
    s=Truss(a.node_ids,a.xyz_m,a.connectivity,a.fixed,a.E_Pa,a.area_m2,f,a.member_role)
    assert np.array_equal(s.free,b.free) and np.array_equal(s.c,b.c)
    assert rel(s.N,b.N[:,:2])<1e-9 and rel(s.V,b.V)<1e-9
    s.xyz=b.xyz.ravel()
    return s
def fit(s,T,y,truth=-1):
    """Nearest point on every *closed finite* damage-response segment, no discretisation."""
    a=np.einsum('ij,ij->j',T,T)
    c=np.divide(y@T,a,out=np.zeros_like(a),where=a>0)
    c=np.clip(c,.1/(1-.1*s.rho),.25/(1-.25*s.rho))
    d=c/(1+s.rho*c);D=norm(y[:,None]-T*c,axis=0)
    if truth>=0:D[truth]=np.inf
    return D,d
def equivalent(s):
    q=np.array([s.row(204,j) for j in range(2)])
    assert np.all(s.F[s.free[q]]==0)
    t=s.Bf[:,q].toarray();ids=np.flatnonzero(np.any(t!=0,axis=1))
    assert list(ids+1)==[8,10,59] and np.linalg.matrix_rank(t[ids])==2
    w=np.linalg.svd(t[ids].T,full_matrices=True)[2][-1]
    a=w*w/s.k[ids]
    tau=a[0]*.15/(1-.15)
    d=tau/(tau+a)
    assert max(abs(t[ids].T@w))<1e-13
    return q,ids,w,a,d
def compare204(s):
    q,ids,w,a,d=equivalent(s)
    z=s.z;assert len(z)==21
    U8,N8,R8=s.direct(i=7,d=.15);U10,N10,R10=s.direct(i=9,d=d[1])
    rem=np.setdiff1d(s.free,s.free[q])
    assert len(rem)==66 and np.max(abs(U8[rem]-U10[rem]))<1e-16
    sigma=rd(P1/'p1_a2_identifiability_prob/metrics.json')['3d']['gr1_01']['near_collision']['sigma_m']
    assert abs(sigma-.01*np.sqrt(np.mean(s.U[:,0]**2)))<1e-18
    data=[];detail=[]
    def one(tag,idx=-1,extra=-1):
        sel=z if idx<0 else np.r_[np.delete(z,idx),extra]
        T=s.template(sel);y=T[:,7]*.15/(1-.15*s.rho[7])
        D,ds=fit(s,T,y,7);j=np.argmin(D)
        assert rel(y,(U8[s.free[sel],0]-s.U[sel,0]))<1e-10
        hard=np.flatnonzero(D<CT*sigma)
        out=dict(plan=tag,remove=s.dof(z[idx]) if idx>=0 else '-',insert=s.dof(extra) if extra>=0 else '-',
                 channels=len(sel),raw=2*len(sel),target=8,nearest=int(j+1),d_best=ds[j],gap_um=D[j]*1e6,
                 d10=ds[9],gap10_um=D[9]*1e6,Dmin=D[j]/sigma,critical_sigma_delta_um=D[j]/CT*1e6,
                 hard_other_count=len(hard),hard_other_ids=' '.join(map(str,hard+1)) or '-')
        data.append(out)
        for k in range(s.m):
            if k==7:continue
            detail.append(dict(plan=tag,remove=out['remove'],insert=out['insert'],other=k+1,
                                   fit_d=ds[k],gap_um=D[k]*1e6,D_delta=D[k]/sigma))
    one('Z')
    for i,h in enumerate(z):
        for e in z:
            if e!=h:one('repeat',i,e)
        for j in range(2):one('XY'[j],i,q[j])
    assert len(data)==463
    width=[max(.1,a[1]*.1/(a[0]*.9+a[1]*.1)),min(.25,a[1]*.25/(a[0]*.75+a[1]*.25))]
    meta=dict(coef_m_N=a,w=w,loss=d,joint8_interval=width,sigma_delta_um=sigma*1e6,
      max_other_m=abs(U8[rem]-U10[rem]).max(),max_other_by_load_m=abs(U8[rem]-U10[rem]).max(0),
      max_R_gap_N=abs(R8-R10).max(),max_N_gap_N=abs(N8-N10).max(),
      delta8_um=(U8[s.free,0]-s.U[:,0])[np.r_[q,s.row(208,2)]]*1e6,
      delta10_um=(U10[s.free,0]-s.U[:,0])[np.r_[q,s.row(208,2)]]*1e6,
      pilot_F=s.F.reshape(-1,3,3).sum(0).T,
      mean_norm_um=norm((U8[s.free,0]-s.U[:,0])[z])*1e6)
    for tag in ('Z','repeat','X','Y'):
        r=[u for u in data if u['plan']==tag]
        meta[tag]=dict(n=len(r),winners=dict(Counter(x['nearest'] for x in r)),hard_sets=dict(Counter(x['hard_other_ids'] for x in r)))
        for k in ['gap_um','Dmin','d_best','gap10_um','critical_sigma_delta_um']:
            y=[v[k] for v in r];meta[tag][k]=[min(y),max(y)]
    return meta,data,detail

