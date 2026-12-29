"""Only forward contrasts. Two supplied states under the same two loads."""
from bridge import *
from state_distance import CertifiedSingles,assess,evaluate_pair,single_values,degree_values,upper
from bounded import prepare,graph_states
from itertools import combinations
from statistics import median

FIRST=.10
SECOND=.1001
BASE=['tangent','total','update','trained1','trained2','trained4']
EXTRA=['at_a','direct_gap']

def observe(x,g):
    d=3*x['rank_R'][:8]+2
    u=np.searchsorted(x['free'],d)
    assert len(u)==8 and np.array_equal(x['free'][u],d)
    return {'vertical8':u,'xyz35':stations(x,g)}

def solve_model(g,out):
    x=bridge(g);F=x['F'];assert len(F)==2
    I=members(x,g)[0];assert len(np.unique(I))==12
    idbar=x['member_ids'][I]
    cfg=jread(RES/'bounded/bounded.json')
    ic=Influence(x,F,I)
    cert=CertifiedSingles(x,F,I)
    op,desc=prepare(x,cfg['cut'],True,(ic.B,ic.Bc,ic.k,ic.K))
    # The full candidate catalogue is the same as in the measurement study.
    graph=list(graph_states(op,F,idxset(x,g),cfg['weights'],(1,2,4)))
    samples=observe(x,g)
    base={key:cert.baseline(s).size() for key,s in samples.items()}
    heads=[dict(**context(g),**cert.diag,**desc,nstations=len(samples['xyz35']),Z=len(samples['vertical8']),
           load1=x['keys'][0],load2=x['keys'][1],members=' '.join(map(str,idbar)))]
    cases={};allstates=[];outputs=[]
    arrays={}
    for j in range(len(I)):
        for d in LEVELS+[SECOND]:
            T,H=single_values(ic,j,d,graph)
            for key,s in samples.items():
                ball=cert.state(j,d,s)
                checks=assess(ball,base[key],{k:v[:,s].ravel() for k,v in H.items()})
                cases[key,j,d]=(checks,T[:,s].ravel())
                t=dict(g=g,output=key,j=j+1,member=idbar[j],role=x['member_role'][I[j]],drop=d,**checks[0].info())
                for method,(info,err) in checks[2].items():t.update(addcols(method+'_',info))
                allstates.append(t)
    # Protect against signs or permutations in the new two-state comparison.
    for key,s in samples.items():
        def record(kind,i,j,dA,dB):
            a,A=cases[key,i,dA];b,B=cases[key,j,dB]
            meta=dict(g=g,output=key,kind=kind,slotA=i+1,slotB=j+1,memberA=idbar[i],memberB=idbar[j],
                      roleA=x['member_role'][I[i]],roleB=x['member_role'][I[j]],dA=dA,dB=dB)
            other=degree_values(ic,i,dA,dB) if kind=='degree' else {}
            evaluation=evaluate_pair(base[key],a,b,A,B,{k:v[:,s].ravel() for k,v in other.items()})
            outputs.append(dict(**meta,**evaluation))
        for d in LEVELS:
            for j,l in combinations(range(12),2):record('position',j,l,d,d)
        for j in range(12):record('degree',j,j,FIRST,SECOND)
        arrays[key+'_dof']=x['free'][s].copy()
        arrays[key+'_node']=x['node_ids'][x['free'][s]//3].copy()
        arrays[key+'_axis']=np.array(list('XYZ'))[x['free'][s]%3]
        arrays[key+'_ref']=np.array([[cases[key,j,d][0][0].ball.floats() for d in LEVELS+[SECOND]] for j in range(12)])
        for name in BASE:
            arrays[key+'_'+name]=np.array([[cases[key,j,d][0][1][name] for d in LEVELS+[SECOND]] for j in range(12)])
    assert len(allstates)==144 and len(outputs)==684
    table(out/'pairs'/(g+'.csv'),outputs)
    table(out/'states'/(g+'.csv'),allstates)
    folder=out/'readings';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/(g+'.npz'),members=idbar,drops=np.array(LEVELS+[SECOND]),loads=x['keys'],**arrays)
    return heads[0],outputs

def describe(q,label):
    v=[r for r in q if int(r['active'])==1]
    col=lambda f:label+'_'+f
    def count(rs,f,t=1):return sum(int(r[col(f)])==t for r in rs)
    def maxc(rs,f):return max([float(r[col(f)]) for r in rs],default='')
    noise=[r for r in q if int(r['below_noise'])==-1]
    high=[r for r in noise if int(r['active'])==1]
    h=dict(arm=label,structures=len(set(r['g'] for r in q)),n=len(q),active=len(v),
        signal_open=sum(int(r['active'])==0 for r in q),noise_below=sum(int(r['below_noise'])==1 for r in q),
        noise_open=sum(int(r['below_noise'])==0 for r in q),noise_above=len(noise),
        median_gap_um=median(float(r['norm_hi_um']) for r in q),absolute=count(q,'absolute'),relative=count(v,'relative'),
        rel_open=count(v,'relative',0),abs_open=count(q,'absolute',0),max_um=maxc(q,'max_um'),max_rel=maxc(v,'rel'),
        max_radius_um=max(float(r['radius_um']) for r in q),above_active=len(high),above_relative=count(high,'relative'))
    if label in BASE:
        both=[r for r in v if int(r[col('both_rel')])==1]
        h.update(both_relative=len(both),both_but_gap_fail=count(both,'relative',-1),both_absolute=count(q,'both_abs'),
            both_abs_but_gap_fail=sum(int(r[col('both_abs')])==1 and int(r[col('absolute')])==-1 for r in q),
            separate=count(q,'separate'),separate_open=count(q,'separate',0),above_separate=count(noise,'separate'),
            gap_ok_separate_fail=sum(int(r[col('relative')])==1 and int(r[col('separate')])==-1 for r in v),
            above_ok_separate_fail=sum(int(r[col('relative')])==1 and int(r[col('separate')])==-1 for r in high))
    return h

def summary(all,groups,output):
    ms=[];details=[];example=[]
    for who,gs in groups:
        sets=[r for r in all if r['g'] in gs]
        if not sets:continue
        for (obs,kind),grouped in group(sets,'output','kind').items():
            for d0 in (['all']+LEVELS if kind=='position' else ['all']):
                rows=[r for r in grouped if d0=='all' or float(r['dA'])==d0]
                for method in (BASE+EXTRA if kind=='degree' else BASE):
                    info=dict(sample=who,output=obs,kind=kind,dA=d0)
                    val=describe(rows,method)
                    ms.append(dict(**info,**val))
                    if who=='all' and d0=='all':
                        for (g,),r in group(rows,'g').items():details.append(dict(g=g,**info,**describe(r,method)))
                        seq=[r for r in rows if int(r['active'])==1]
                        if seq:
                            for field in ['max_um','rel']:
                                r=max(seq,key=lambda z:float(z[method+'_'+field]))
                                example.append(dict(method=method,by=field,**r))
    table(output/'summary.csv',ms);table(output/'per_model.csv',details);table(output/'examples.csv',example)

def run(out,models):
    assert_fresh(out)
    log=[];records=[];start=clock()
    for g in models:
        z,t=solve_model(g,out);log.append(z);records.extend(t)
        print(g,len(records),round(clock()-start,2),flush=True)
    table(out/'structures.csv',log)
    summary(records,[('all',models),('grid',[g for g in models if int(g[1:])<100]),
                ('truss',[g for g in models if int(g[1:])>=100])],out)
    provenance(out/'environment.json',[__file__,ENGINE/'state_distance.py',ENGINE/'enclosure.py',
          ENGINE/'reanalysis.py',ENGINE/'bounded.py',RES/'bounded/bounded.json',BRIDGE/'index.csv'])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--models',nargs='+')
    a=cli.parse_args();run(a.out,a.models or list(BR))

