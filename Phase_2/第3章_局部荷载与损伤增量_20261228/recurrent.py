"""Public reusable CPU path for specified repeated queries. No inference.
Use the JSON request/output pairs in results/recurrent as a template.
"""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'solver'))
from core import load,dump,table,np,exact
from model_io import parse,simple,numeric,require,unique_keys
from reanalysis import refactor_change
from repeat import Measurement,Library,SingleCatalog
def sample():
    s=load(ROOT/'inputs/bridge/G49.npz')
    sta=s['rank_R'][:8]
    # Fixed-order eight-site demo, plus the named example if not in these eight.
    sta=[int(s['node_ids'][q]) for q in sta]
    if 127 not in sta:sta.append(127)
    return dict(units='N,m',observations=[[n,'Z'] for n in sta],loads=['C06','WX'],
        points=[[127,0,0,-1000],[1,100,60,0],[140,120,-200,830]],
        states=[[[1743,.0001]],[[1742,.0001]],[[1743,.10],[1742,.03]],[[911,.1],[1743,.1],[1742,.04]]])
class RequestEngine:
    def __init__(self,case,labels,station_ids):
        self.case=case
        self.nodes={int(n):i for i,n in enumerate(case.ids['node_ids'])}
        self.bars={int(m):i for i,m in enumerate(case.ids['member_ids'])}
        self.x=x=case.x
        require(len(labels)>0 and len(set(labels))==len(labels) and all(k in case.names for k in labels),'Use unique load names')
        self.keys=labels;self.F=(case.C[[case.names.index(k) for k in labels]]@x['F'])
        self.Y,self.sy=exact(x,self.F,True)
        ix={q:i for i,q in enumerate(x['free'])}
        require(len(station_ids)>0,'Request at least one free displacement')
        dofs=[]
        for k,a in station_ids:
            require(simple(k) and k in self.nodes and a in ('X','Y','Z'),'Invalid observation')
            v=3*self.nodes[k]+'XYZ'.index(a)
            require(v in ix and ix[v] not in dofs,'Duplicate or constrained observation')
            dofs.append(ix[v])
        self.S=np.array(dofs);self.cols=station_ids
        self.nom=self.Y[0][:,self.S];self.measurement=None;self.library=None;self.compact=None;self.catalog_name=None
    def points(self,values):
        """One point load per row [original node, fx,fy,fz]. Output axes (rows,observations), in m."""
        require(all(simple(r[0]) and r[0] in self.nodes and len(r)==4 and all(map(numeric,r[1:])) for r in values),'Invalid point force')
        if self.measurement is None:self.measurement=Measurement(self.x,self.sy[-1],self.S)
        return self.measurement.point([self.nodes[r[0]] for r in values],[r[1:] for r in values])
    def reduced(self,states,use_catalog=None):
        """Fixed-force stiffness reductions. Each row is [[original bar,d],...]; returns m."""
        require(len(states)>0 and all(len(row)>0 for row in states),'Empty state')
        for row in states:
            for m,d in row:
                require(simple(m) and m in self.bars and numeric(d) and 0<d<1.-1.e-8,'Need valid member and drop')
            require(len(row)==len(set(v[0] for v in row)),'Duplicate bar in one state')
        ret=np.empty((len(states),len(self.keys),len(self.S)))
        if use_catalog:
            require(all(len(row)==1 for row in states),'All-member catalog is for single changes only')
            if self.compact is None or self.catalog_name!=use_catalog:
                if use_catalog=='block':self.compact=SingleCatalog(self.sy,self.Y,self.S)
                elif use_catalog=='dual':
                    from reciprocity import ReciprocalCatalog,JIT
                    require(JIT,'Numba is needed for compiled reciprocal catalog')
                    self.compact=ReciprocalCatalog(self.sy,self.Y,self.S)
                elif use_catalog=='selected':
                    from selinv import SelectedCatalog
                    self.compact=SelectedCatalog(self.sy,self.Y,self.S)
                else:raise ValueError('Unknown catalog method')
                self.catalog_name=use_catalog
            idx=np.array([self.bars[row[0][0]] for row in states],int)
            return self.compact.query(idx,[row[0][1] for row in states])
        I=sorted({self.bars[m] for row in states for m,d in row})
        if self.library is None or not set(I).issubset(self.library.I):
            self.library=Library(self.x,self.sy,self.Y,np.array(I),self.S)
        for n in sorted(set(map(len,states))):
            where=[i for i,row in enumerate(states) if len(row)==n]
            ids=np.array([[self.bars[m] for m,d in states[i]] for i in where])
            values=np.array([[d for m,d in states[i]] for i in where])
            ret[where]=self.library.for_members(ids,values)
        return ret
def export(case,request,out,check=True,catalog=None):
    if out.exists():raise FileExistsError(out)
    require(request['units']=='N,m','Use N and m')
    engine=RequestEngine(case,request['loads'],request['observations'])
    points=request.get('points',[]);states=request.get('states',[])
    require(points or states,'Empty request')
    out.mkdir(parents=True)
    dump(out/'request.json',request);r=[]
    for i,(nd,axis) in enumerate(engine.cols):r.append(dict(col=i,node=nd,axis=axis))
    table(out/'station_ids.csv',r)
    fields=dict(u0=engine.nom,free_idx=engine.S,loads=np.array(engine.keys))
    checks=[];readings=[]
    for vec,name in zip(engine.nom,engine.keys):
        for (nd,a),v in zip(engine.cols,vec):readings.append(dict(kind='intact',row=0,load=name,node=nd,axis=a,value_um=1e6*v))
    if points:
        y=fields['point_u']=engine.points(points)
        for i,(vec,load0) in enumerate(zip(y,points)):
            if check:
                F=np.zeros((1,engine.x['xyz_m'].size));F.reshape(-1,3)[engine.nodes[load0[0]]]=load0[1:]
                ref=exact(engine.x,F)[0][0,engine.S]
                checks.append(dict(kind='point_u',row=i+1,abs_m=np.max(abs(vec-ref))))
            for (nd,a),v in zip(engine.cols,vec):readings.append(dict(kind='point_u',row=i+1,load='point',node=nd,axis=a,value_um=1e6*v))
    if states:
        y=fields['state_du']=engine.reduced(states,catalog)
        for i,(matrix,changes) in enumerate(zip(y,states)):
            if check:
                I=np.array([engine.bars[m] for m,d in changes]);d=np.array([d for m,d in changes])
                ref=refactor_change(engine.x,engine.F,*engine.sy[:3],engine.Y,I,d)[0][0][:,engine.S]
                checks.append(dict(kind='state_du',row=i+1,abs_m=np.max(abs(matrix-ref))))
            for vec,name in zip(matrix,engine.keys):
                for (nd,a),v in zip(engine.cols,vec):readings.append(dict(kind='state_du',row=i+1,load=name,node=nd,axis=a,value_um=1e6*v))
    table(out/'readings.csv',readings);np.savez_compressed(out/'measurements_SI.npz',**fields)
    if check:
        table(out/'checks.csv',checks)
        print('Largest difference (m)',max(v['abs_m'] for v in checks))
    return engine
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--model',type=Path,default=ROOT/'inputs/examples/G49_6.json')
    cli.add_argument('--request',type=Path)
    cli.add_argument('--catalog',choices=['block','dual','selected'])
    cli.add_argument('--no-check',action='store_true',help='Omit independent per-state reassembly')
    a=cli.parse_args()
    if not a.request and a.model.name!='G49_6.json':cli.error('Supply --request for a new model')
    Q=json.loads(a.request.read_bytes(),object_pairs_hook=unique_keys) if a.request else sample()
    if a.catalog and not a.request:Q['states']=Q['states'][:2]
    export(parse(a.model),Q,a.out,not a.no_check,a.catalog)

