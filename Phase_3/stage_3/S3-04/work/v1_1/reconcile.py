"""S3-04 v1.1 nominal sensitivity and independent reconciliation. Never import review/work code."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import datetime,hashlib,json,sys,time,platform,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import scipy,psutil,threadpoolctl
from scipy.spatial import cKDTree
from scipy.special import ndtri

A=Path(__file__).resolve().parent
D=A.parent
P=D.parents[2]
R=D.parent/'review'
ORDER=[25,32,33,26,27,28,29,30,31,34]
BASE='7f8bfc511483e32532cf85c1bd4374e5c2a92a0dd1a01dd7396d20735456bf6a'
EPS=1.e-12
STAR=ndtri(.95)+ndtri(.8)
OBS=np.sqrt(2.)*1.25
LABELS=['C06','WX','WY','AY','AX']
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1048576),b''):h.update(buf)
    return h.hexdigest()
def jread(p):return json.loads(p.read_text('utf-8-sig'))
def table(p):return pd.read_csv(p,float_precision='round_trip')
def write(p,data):
    with p.open('x',encoding='utf8') as fp:
        json.dump(data,fp,allow_nan=False,ensure_ascii=False,indent=2,default=lambda x:x.item())
def save(out,name,x):
    pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',mode='x',float_format='%.17g')
def snap():
    _=np.ones((16,16))@np.ones((16,1))
    threadpoolctl.threadpool_info()
    a=threadpoolctl.threadpool_info()
    assert all(p['num_threads']==1 for p in a)
    return a
class Files:
    def __init__(self):
        self.rows=[]
        self.frozen=jread(self.read(D/'delivery.json','baseline','files',BASE))['files']
    def read(self,p,step,fields,expect=None):
        if p.is_relative_to(D) and p.relative_to(D).as_posix() in getattr(self,'frozen',{}):
            expect=self.frozen[p.relative_to(D).as_posix()]
        actual=sha(p)
        self.rows.append(dict(time=now(),phase=step,path=p.relative_to(P).as_posix(),fields=fields,
            sha256=actual,status='pinned' if expect is None else 'ok' if expect==actual else 'failed'))
        if expect is not None and expect!=actual:raise ValueError(str(p))
        return p

def package(g,lib,log):
    item=next(r for r in lib['graphs'] if r['g']==g)
    keys='xyz_m conn0 member_role free0 F_N load_id U_m_per_N w_primary w_mech'.split()
    p=D/item['file']
    with np.load(log.read(p,'nominal',','.join(keys),item['sha256']),allow_pickle=False) as f:
        x={k:f[k] for k in keys}
    assert list(x['load_id'])==['C06','WX','WY','AY','skew30','skew45','skew60']
    X=x['xyz_m']
    bar=x['conn0']
    F=x['F_N']
    free=x['free0']
    roles=x['member_role']
    web=roles=='web'
    gap=np.minimum(X[:,0]-X[:,0].min(),X[:,0].max()-X[:,0])
    end=web&(gap[bar].min(1)<=1e-6)
    wx,wy=F[:,1],F[:,2]
    l2=lambda v:float(np.linalg.norm(v))
    def axes(f):return [f[free%3==j] for j in range(3)]
    a,b=axes(wx),axes(wy)
    u,v=np.array([sum(i) for i in a]),np.array([sum(i) for i in b])
    hor=lambda u:float(np.hypot(u[0],u[1]))
    row=dict(g=g,WX_norm_N=l2(wx),WY_norm_N=l2(wy),WX_x_N=u[0],WX_y_N=u[1],WX_z_N=u[2],
        WX_y_norm_N=l2(a[1]),WY_x_N=v[0],WY_y_N=v[1],WY_z_N=v[2],
        angle_WX_WY_deg=np.degrees(np.arccos(np.clip((wx@wy)/(l2(wx)*l2(wy)),-1,1))),
        horizontal_ratio=hor(v)/hor(u),equal_horizontal_multiplier=hor(u)/hor(v),
        web=int(web.sum()),end_web=int(end.sum()))
    assert abs(l2(wx)/l2(wy)-1)<1e-12
    for key in ['w_primary','w_mech']:
        w=x[key]
        assert abs(w[web].sum()-1/30)<1e-13 and abs(w.sum()-.1)<1e-13
        row[key+'_web_pct']=100*w[end].sum()/w[web].sum()
        row[key+'_all_pct']=100*w[end].sum()/w.sum()
    return x,row

def mirrors(g,x):
    X=x['xyz_m']
    b=x['conn0']
    index={tuple(sorted(pair)):i for i,pair in enumerate(b)}
    assert len(index)==len(b)
    kd=cKDTree(X)
    nodes=[]
    bars=[]
    worst=0.
    for ax in (0,1):
        coords=X.copy()
        coords[:,ax]=X[:,ax].min()+X[:,ax].max()-X[:,ax]
        d,j=kd.query(coords,k=2)
        p=j[:,0]
        worst=max(worst,float(d[:,0].max()))
        assert worst<=1e-8 and np.all(d[:,1]>1e-8) and np.array_equal(p[p],np.arange(len(p)))
        q=np.array([index[tuple(sorted(pair))] for pair in p[b]])
        assert np.array_equal(q[q],np.arange(len(q))) and np.array_equal(x['member_role'][q],x['member_role'])
        nodes.append(p)
        bars.append(q)
    for p,q in [nodes,bars]:assert np.array_equal(p[q],q[p])
    bx,by=bars
    orbit=np.stack([np.arange(len(b)),bx,by,bx[by]],axis=1)
    return orbit,nodes,worst

def midfields(g,x,V):
    X=x['xyz_m']
    free=x['free0']
    top=np.unique(x['conn0'][x['member_role']=='upper_chord'])
    f=x['F_N']
    L=np.linalg.norm(f[:,1])
    def column(w):
        v=np.zeros(X.size)
        v[3*top+2]=-np.asarray(w,dtype=np.float64)
        v=v[free]
        return v*(L/np.linalg.norm(v))
    packet={'g':g,'top_nodes':len(top)}
    variants={}
    for i,k in enumerate(['x','y']):
        mid=(X[:,i].min()+X[:,i].max())*.5
        t=X[top,i]
        near=abs(t-mid)<=EPS
        packet['on_'+k+'_mid']=near.sum()
        packet['exact_'+k]=(t==mid).sum()
        packet['strict_diff_'+k]=((t>mid)!=(t>mid+EPS)).sum()
        variants[k]=dict(ge=column(t>=mid),gt=column(t>mid+EPS),
            half_mid=column(np.where(near,.5,t>mid+EPS)),strict=column(t>mid))
    assert np.allclose(variants['y']['ge'],f[:,3],rtol=1e-12,atol=1e-12)
    # U=kc||v||² and R=kc||v|| |v^T f|. Archived G is in mm/N.
    norms=np.sqrt(np.einsum('ij,ij->i',V,V))
    assert np.all(norms>0)
    scale=1e6*x['U_m_per_N']/norms
    data={}
    for mode in ['ge','half_mid','gt','strict']:
        F=np.column_stack((f[:,:3],variants['y'][mode],variants['x'][mode]))
        resp=scale[:,None]*abs(V@F)
        res=dict(zip(LABELS,resp.T))
        res.update(D=np.linalg.norm(resp[:,:2],axis=1)/OBS,S5=np.linalg.norm(resp,axis=1),
                   drop2=np.linalg.norm(resp[:,2:],axis=1))
        data[mode]=res
    return packet,data

def twin(x,V,nodes,orbit):
    a,b=221,425
    along=[i for i in (1,2,3) if orbit[a,i]==b]
    assert len(along)==1
    code=along[0]
    p=np.arange(len(x['xyz_m']))
    sign=np.ones(3)
    for k in (0,1):
        if code&(1<<k):
            p=nodes[k][p]
            sign[k]=-1
    full=np.zeros((2,x['xyz_m'].size))
    full[:,x['free0']]=V[[a,b]]
    h,j=full.reshape(2,-1,3)
    delta=j-h[p]*sign
    ref=np.max(abs(j))
    dx=delta[:,0]
    return dict(g=26,member1_a=222,member1_b=426,mirror=['','X','Y','XY'][code],
        v_ref_m_N=ref,x_shift_m_N=dx.mean(),x_rel=np.max(abs(dx))/ref,
        x_centered_rel=np.max(abs(dx-dx.mean()))/ref,yz_rel=np.max(abs(delta[:,1:]))/ref,
        x_norm2_a=float(h[:,0]@h[:,0]),x_norm2_b=float(j[:,0]@j[:,0]),
        z_norm2_a=float(h[:,2]@h[:,2]),z_norm2_b=float(j[:,2]@j[:,2]))

def library(out,base,scales):
    lib=json.loads(json.dumps(base))
    stats=pd.DataFrame(scales)
    w=stats.w_primary_web_pct.mean()
    z=stats.w_mech_web_pct.mean()
    lib['version']='S3-04 v1.1 / 2026-12-26'
    lib['source_library_sha256']=sha(D/'library.json')
    lib['read']='本版仅补名义量与解释，文件路径按本索引所在目录解析。沿用原十个设计包，检查各图 SHA256。只向设计端提供索引及所列 NPZ。'
    lib['forces']['scale_note']='WX 与 WY 等自由力二范数。逐图 horizontal_ratio 是 WY 与 WX 的自由节点水平合力模长之比。它不代表实测基底剪力或等吨位试验。等合力也不能消除空间分布与竖向力差异。'
    lib['forces']['AY_rule']='沿用原坐标直接比较 y ≥ (ymax+ymin)/2，中面全计。冻结施力节点后随物理轴转动。没有引入其他候选。'
    lib['weights']['note']='先取每图端腹杆占该图腹杆质量的百分比，再按十图等权。ratio 是两个百分比均值的比。w_primary 仍为主指标，w_mech 只作无权柔度副指标。'
    lib['nominal_summary']=dict(horizontal_ratio_min=stats.horizontal_ratio.min(),
        horizontal_ratio_max=stats.horizontal_ratio.max(),primary_pct_of_web=w,mech_pct_of_web=z,
        ratio=z/w,primary_pct_of_all=stats.w_primary_all_pct.mean(),mech_pct_of_all=stats.w_mech_all_pct.mean())
    for it in lib['graphs']:
        it['file']=os.path.relpath(D/it['file'],out).replace('\\','/')
        it['nominal_scale']={k:v for k,v in next(r for r in scales if r['g']==it['g']).items()
                             if k not in ['g','equal_horizontal_multiplier']}
    write(out/'library.json',lib)
    save(out,'load_scale',stats.sort_values('g'))
    return lib['nominal_summary']
