"""Portable forward-only interface. All response arrays are in m / N. No project resources needed."""
from core import *
from dataclasses import dataclass
from scipy.sparse.csgraph import connected_components
@dataclass
class Case:
    x:dict
    ids:dict
    basic:list
    names:list
    C:np.ndarray
    desc:dict
    gravity:dict
    state:dict
    def actual(self):
        return dict(self.x,F=self.C@self.x['F'])
def require(ok,reason):
    if not ok:raise ValueError(reason)
def simple(v):
    return type(v) is int and 0<v<2**63
def numeric(v):
    return type(v) in (int,float) and np.isfinite(float(v))
def labels(v):
    return isinstance(v,list) and len(v)>0 and all(isinstance(k,str) and k.strip()==k and 0<len(k)<=100 and k[0] not in '=+-@' and '\n' not in k and '\r' not in k for k in v) and len(set(v))==len(v)
def encode(x,ids,base,names,C,desc,gravity=None):
    n=ids['node_ids'].astype(int);m=ids['member_ids'].astype(int)
    p=x['xyz_m'];s=np.zeros(p.size,dtype=int);s[x['fixed']]=1;s=s.reshape(-1,3)
    nodes=[[int(k),*v.tolist(),*w.tolist()] for k,v,w in zip(n,p,s)]
    bars=[[int(k),int(n[i]),int(n[j]),float(E),float(A),str(role)] for k,(i,j),E,A,role in zip(m,x['connectivity'],x['E_Pa'],x['area_m2'],x['member_role'])]
    ext=[]
    for field in x['F']:
        nod=field.reshape(-1,3);use=np.flatnonzero(np.any(nod!=0,axis=1))
        ext.append([[int(n[i]),*nod[i].tolist()] for i in use])
    return dict(schema='truss-forward-1',units='m,N,Pa,m2',description=desc,
        node_columns=['id','x','y','z','fix_X','fix_Y','fix_Z'],nodes=nodes,
        bar_columns=['id','i','j','E','A','role'],bars=bars,load_columns=['id','Fx','Fy','Fz'],
        complete_forces=True,basic_names=base,loads=ext,combination_names=names,coefficients=np.asarray(C).tolist(),
        bare_gravity=gravity)
def save_case(path,obj):
    # Keep one record per line and preserve binary64 round trips.
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    j=lambda a:json.dumps(a,ensure_ascii=False,allow_nan=False)
    def val(k,x):
        if k=='loads':return '[\n' + ',\n'.join('[\n'+',\n'.join(j(b) for b in a)+'\n]' for a in x)+'\n]'
        if k in ('nodes','bars','coefficients'):return '[\n'+',\n'.join(j(a) for a in x)+'\n]'
        return j(x)
    text='{\n'+',\n'.join(j(k)+': '+val(k,v) for k,v in obj.items())+'\n}\n'
    path.write_text(text,encoding='utf8')
def unique_keys(pairs):
    x=dict(pairs)
    require(len(x)==len(pairs),'Duplicate field in JSON object')
    return x
def parse(path):
    return decode(json.loads(Path(path).read_bytes(),object_pairs_hook=unique_keys))
def decode(a):
    require(a.get('schema')=='truss-forward-1' and a.get('units')=='m,N,Pa,m2','Expected truss-forward-1, SI units m,N,Pa,m2')
    require(a.get('complete_forces') is True,'Supply complete nodal loads including constrained components. No automatic weight.')
    require(a.get('node_columns')==['id','x','y','z','fix_X','fix_Y','fix_Z'] and a.get('bar_columns')==['id','i','j','E','A','role'] and a.get('load_columns')==['id','Fx','Fy','Fz'],'Unexpected schema/column order')
    nodes,bars=a['nodes'],a['bars']
    require(nodes and bars and all(len(r)==7 and simple(r[0]) and all(map(numeric,r[1:4])) and all(type(v) is int and v in (0,1) for v in r[4:]) for r in nodes),'Invalid node rows')
    pos={r[0]:i for i,r in enumerate(nodes)}
    require(len(pos)==len(nodes),'Duplicate node IDs')
    require(all(len(r)==6 and all(map(simple,r[:3])) and r[1] in pos and r[2] in pos and r[1]!=r[2] and all(numeric(z) and z>0 for z in r[3:5]) and isinstance(r[5],str) and r[5] for r in bars),'Invalid material or bar, missing endpoint, or zero length')
    require(len({r[0] for r in bars})==len(bars),'Duplicate member IDs')
    p=np.array([r[1:4] for r in nodes],float);mask=np.array([r[4:] for r in nodes],bool)
    c=np.flatnonzero(mask);f=np.flatnonzero(~mask)
    require(len(c)>0 and len(f)>0,'Missing restraint or no active DOFs')
    con=np.array([[pos[i],pos[j]] for _,i,j,*_ in bars],np.int64)
    ell=norm(p[con[:,1]]-p[con[:,0]],axis=1)
    require(np.all(np.isfinite(ell)) and min(ell)>0,'Zero or invalid bar length')
    adj=sp.csr_matrix((np.ones(len(con)),con.T),shape=(len(p),len(p)))
    require(connected_components(adj,directed=False)[0]==1,'Disconnected model. Submit each connected model separately.')
    base=a['basic_names'];cases=a['combination_names']
    require(labels(base) and labels(cases),'Load names must be unique nonempty strings')
    require(len(a['loads'])==len(base),'Mismatch in number of basic loads')
    loads=np.zeros((len(base),len(p),3))
    for row,L in zip(loads,a['loads']):
        require(all(len(r)==4 and simple(r[0]) and r[0] in pos and all(map(numeric,r[1:])) for r in L),'Invalid nodal force')
        require(len({r[0] for r in L})==len(L),'Combine duplicate node loads within each basic field first')
        if L:row[[pos[r[0]] for r in L]]=np.array([r[1:] for r in L],float)
    require(len(a['coefficients'])==len(cases) and all(len(r)==len(base) and all(map(numeric,r)) for r in a['coefficients']),'Incorrect coefficient matrix')
    C=np.array(a['coefficients'],float)
    g=a.get('bare_gravity')
    if g is not None:
        require(g.get('included') is True and g.get('basic') in base,'Specify existing bare-weight basis and included=true')
        require(all(numeric(g[k]) and g[k]>0 for k in ('density_kg_m3','acceleration_m_s2')) and g.get('axis')=='-Z','Need positive density and gravitational acceleration, -Z up-axis convention')
    ids={'node_ids':np.array(list(pos),np.int64),'member_ids':np.array([r[0] for r in bars],np.int64)}
    x=dict(xyz_m=p,connectivity=con,length_m=ell,E_Pa=np.array([r[3] for r in bars],float),area_m2=np.array([r[4] for r in bars],float),
       member_role=np.array([r[5] for r in bars]),free=f,fixed=c,F=loads.reshape(len(base),-1))
    require(np.isfinite(x['E_Pa']*x['area_m2']/ell).all(),'Invalid stiffness')
    return Case(x,ids,base,cases,C,a.get('description',{}),g,{})
def change(case,member,drop,mode='M'):
    require(not case.state,'Single member change relative to a healthy structure only')
    require(simple(member) and mode in ('M','G') and numeric(drop) and 0<drop<1,'Specify a valid member, M/G and a fraction 0<d<1')
    ix=np.flatnonzero(case.ids['member_ids']==member)
    require(len(ix)==1,'Unknown member ID')
    i=int(ix[0]);x=case.x;g=case.gravity
    A=x['area_m2'].copy();F=x['F'].copy();force=0.
    if mode=='G':
        require(g is not None,'G requires mass, gravity and an existing basic load containing the bar weights')
        force=drop*A[i]*x['length_m'][i]*g['density_kg_m3']*g['acceleration_m_s2']
        F[case.basic.index(g['basic']),3*x['connectivity'][i]+2]+=force/2.
    A[i]*=1-drop
    return Case(dict(x,area_m2=A,F=F),case.ids,case.basic,case.names,case.C,case.desc,g,
           dict(member=member,index=i,drop=drop,mode=mode,weight_removed_N=float(force)))
class LinearFE:
    """One positive-pivot sparse factorization. No nodal loads assumed."""
    def __init__(self,x):
        self.x=x
        self.B,self.C,self.k,self.K=system(x);self.lu=factor(self.K)
    def solve(self,F):
        u=self.lu.solve(F[:,self.x['free']].T.copy()).T
        return from_u(self.x,F,u,self.B,self.C,self.k)
    def single(self,case,changed,Y):
        require(self.x is case.x and not case.state and changed.state,'Supply base factorization and corresponding perturbed case')
        state=changed.state;i=state['index'];d=state['drop'];F=changed.x['F'];f=case.x['free']
        b=self.B.getrow(i).toarray().ravel()
        df=(F-case.x['F'])[:,f]
        nonzero=np.any(df!=0.,axis=1)
        vh=self.lu.solve(np.column_stack((b,df[nonzero].T))).T;v=vh[0]
        chi=self.k[i]*(b@v);den=1.-d*chi
        require(den>1e-10 and -1e-8<=chi<=1.00000001,'Rank-one denominator or leverage check failed. Reassemble the structure.')
        h=np.zeros_like(Y[0]);h[nonzero]=vh[1:]
        du=h+(d/den)*(Y[1][:,i]+self.k[i]*(h@b))[:,None]*v[None]
        k=self.k.copy();k[i]*=1-d
        new=from_u(changed.x,F,Y[0]+du,self.B,self.C,k)
        # Use the change in stiffness explicitly, avoiding cancellation in very small increments.
        dn=(self.B@du.T).T*k;dn[:,i]-=d*Y[1][:,i]
        dr=(self.C.T@dn.T).T-(F-case.x['F'])[:,case.x['fixed']]
        return new,[du,dn,dr],dict(chi=float(chi),denominator=float(den))
