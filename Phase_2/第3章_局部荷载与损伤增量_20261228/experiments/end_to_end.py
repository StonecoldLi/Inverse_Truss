"""Cold from UTF-8 JSON in memory to complete numerical fields and review list."""
from bridge import *
from model_io import encode,decode,unique_keys,LinearFE
from main_load import inputs
from response import audit_response
from timing import bench,info
from bounded import prepare
from graph_filter import cycles
from query import run as public
def sources(x,A,K,t):
    template=parse(INPUT/'dev_C1_S5_02.json')
    assert relative(template.C@x['base8'],A[:30])<1e-12
    for mode in ['regular','local']:
        if mode=='regular':
            F=x['base8'];labels=template.basic;names=template.names;C=template.C;gr=template.gravity
        else:
            pick=np.r_[42:46,54:66];F=A[pick]
            labels=names=list(map(str,np.array(K)[pick]));C=np.eye(len(pick));gr=None
        obj=encode(dict(x,F=F),x,labels,names,C,dict(tag=t),gr)
        yield mode,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode('utf8'),C@F
def run(out,models,reps):
    assert_fresh(out);start=clock();raw=[];assess=[]
    net=weights('gnn',11)
    import torch
    assert torch.get_num_threads()==1
    coef=jread(RES/'bounded/bounded.json')['weights']
    def each(payload,arm):
        case=decode(json.loads(payload,object_pairs_hook=unique_keys))
        if arm=='guard4':
            res=public(case,method='guard',steps=4)
            return res['Y'],res['audit'],res['info']['used'],res['member_cap']
        x=case.x
        if arm=='FE':basic=LinearFE(x).solve(x['F'])
        elif arm=='GNN11':basic=solve(x,'gnn',net)
        elif arm=='Band2':basic=next(cycles(prepare(x)[0],x['F'],coef,(2,)))[1]
        if case.C.shape[0]==case.C.shape[1] and np.array_equal(case.C,np.eye(len(case.C))):
            Y=basic
        else:Y=combine(case.C,basic)
        return Y,audit_response(case,Y,'fe' if arm=='FE' else arm),arm,None
    p=out/'per_structure';p.mkdir(exist_ok=True)
    for g in models:
        t=BR[g]['tag'];x,A,K=inputs(t,INPUT/'complex')
        rs=[];checklist=[];rng=np.random.default_rng(73610+int(g[1:]))
        for scenario,buf,F in sources(x,A,K,t):
            truth=exact(x,F)
            arms={s:(lambda arm=s:each(buf,arm)) for s in ('FE','GNN11','Band2','guard4')}
            h=info(g,scenario,'end_to_end',len(F),0,'UNR')
            for key,fn in arms.items():
                y,a,used,cap=fn()
                e=numeric(truth,y);tally={}
                for sign,name in ((1,'T'),(-1,'C')):
                    mag=sign*truth[1];judge=a['env'][name]
                    best=mag.max(axis=0);chosen=mag[judge['index'],np.arange(len(best))]
                    pos=best>0
                    miss=pos&((~judge['positive'])|(chosen<best-np.maximum(1e-6,abs(best)*1e-8)))
                    tally[name+'_present']=pos.sum();tally[name+'_miss']=miss.sum()
                    tally[name+'_maxloss_N']=np.max((best-chosen)[pos],initial=0.)
                checklist.append(dict(**h,method=key,actually=used,size=len(buf),E=e['E'].mean(),hits=int(e['joint'].sum()),
                                    priority=int(a['priority'].sum()),sha=hashlib.sha256(buf).hexdigest(),**tally))
                del y,a,cap
            bench(arms,h,rng,rs,reps)
        raw.extend(rs);assess.extend(checklist)
        table(p/(g+'_raw.csv'),rs);table(p/(g+'_quality.csv'),checklist)
        print(g,round(clock()-start,1),flush=True)
    table(out/'raw.csv',raw);table(out/'quality.csv',assess)
    provenance(out/'environment.json',[__file__,ENGINE/'query.py',ENGINE/'model_io.py',ENGINE/'response.py',ROOT/'experiments/timing.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--models',nargs='+');cli.add_argument('--reps',type=int,default=7)
    a=cli.parse_args();run(a.out,a.models or list(BR)[:30],a.reps)

