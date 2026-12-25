"""Evaluation-only. Read the two frozen codes, never fit, score or change either decision."""
from versions import *
import math,time,sys,psutil
from collections import Counter,defaultdict
L=('z_55','xyz_35')
N=60000

def near(a,b):
    check(abs(float(a)-float(b))<=1e-11,(a,b))
def ratio(a,b):
    return a/b if b else None

def tabulate(pins):
    def take(name):
        return parse(read(D/name,pins[D][name],'archived_evaluation'))
    # Two method rows are matched using the original case key, not their row order.
    buckets=defaultdict(Counter)
    paired={}
    examples=[]
    for line,r in enumerate(take('actions.csv'),2):
        l,g,m,t=r['design'],int(r['g']),int(r['file_row0']),int(r['true0'])
        d=float(r['d'])
        h=m<2*N
        k='H' if h else 'D'
        check(l in L and 25<=g<=54 and N<=m<3*N and r['kind']==k and int(r['error_row0'])==m-N,'case')
        check((t==-1 and d==0.) if h else (t>=0 and .1<=d<=.25),'truth')
        alarm=int(r['alarm'])
        ids=list(map(int,r['issued0'].split('|'))) if r['issued0'] else []
        a,b=r['q4'],r['q0_5']
        check(r['issued0']==(r['pre0'] if alarm else '') and alarm==int(bool(ids)) and
              0<=len(ids)<=3 and len(ids)==len(set(ids)),'issued')
        orig='N' if not ids else ('H' if h else 'C' if ids[0]==t else 'W')
        check(a==orig and (b==a or (alarm and b=='R')),'policy drift')
        op=bool(a=='C' and b=='R')
        group=buckets[l,g]
        group['n'+k]+=1
        group[k+'_alarms']+=alarm
        group[k+'_rods']+=len(ids)
        if alarm:group[k+'_len'+str(len(ids))]+=1
        if b=='R':
            group[k+'_defer']+=1
            group[k+'_defer_rods']+=len(ids)
            if h:
                group['H_delta']-=float(r['H4_4'])
            else:
                group['lost' if op else 'avoided']+=1
                group['C_delta' if op else 'W_delta']+=float(r['H4_ref'])-float(r['H4_4'])
        if (alarm and len(ids)<3) or (m==120595):
            examples.append(dict(design=l,actions_line=line,file_row0=m,g=g,kind=k,true0=t,
                  issued0=r['issued0'],q4=a,q0_5=b))
        if m not in paired:paired[m]=[(g,t,r['d']),{}]
        pairkey,actions=paired[m]
        check(pairkey==(g,t,r['d']) and l not in actions,(m,'pair mismatch'))
        actions[l]=(line,a,b,op)
    check(len(paired)==2*N,'incomplete paired records')
    union=[]
    cells=defaultdict(Counter)
    for m,(key,states) in sorted(paired.items()):
        check(set(states)==set(L),(m,'missing layout'))
        if m<2*N:continue
        z,x=[states[l] for l in L]
        cat=('both' if x[3] else 'z_only') if z[3] else ('xyz_only' if x[3] else 'neither')
        cells[key[0]][cat]+=1
        if cat!='neither':
            union.append(dict(file_row0=m,g=key[0],true0=key[1],d=key[2],lost_correct=cat,
                      z_line=z[0],z_q4=z[1],z_q0_5=z[2],xyz_line=x[0],xyz_q4=x[1],xyz_q0_5=x[2]))
    G=list(range(25,55))
    strata={g:('C1' if g<35 else 'C2' if g<45 else 'F1') for g in G}
    joint=[]
    for group in ['all','C1','C2','F1']+G:
        sel=[g for g in G if group in ('all',g,strata[g])]
        x=Counter()
        for g in sel:x.update(cells[g])
        n=sum(x.values())
        n0=x['both']+x['z_only'];n1=x['both']+x['xyz_only']
        check(n==sum(buckets[L[0],g]['nD'] for g in sel) and
              [n0,n1]==[sum(buckets[l,g]['lost'] for g in sel) for l in L],'paired margins')
        joint.append(dict(scope=group,graphs=len(sel),nD=n,Z_lost=n0,XYZ_lost=n1,
                     both=x['both'],Z_only=x['z_only'],XYZ_only=x['xyz_only'],neither=x['neither'],
                     either=n-x['neither'],both_over_Z=ratio(x['both'],n0),both_over_XYZ=ratio(x['both'],n1)))
    check(len(union)==1608 and joint[0]['both']==142 and joint[0]['Z_only']==joint[0]['XYZ_only']==733,'node L44')
    check(next(r for r in union if r['file_row0']==120595)['lost_correct']=='both','paired example')
    risk={(r['design'],int(r['g'])):r for r in take('risk_by_graph.csv') if r['q_pct']=='0.5'}
    tr={(r['design'],r['weight'],r['q_pct']):r for r in take('tradeoff.csv')}
    tails={(r['design'],r['group']):r for r in take('tails.csv') if r['q_pct']=='0.5'}
    costs=[];den=[];contrast=[]
    for l in L:
        groups=[buckets[l,g] for g in G]
        total=Counter()
        for row in groups:total.update(row)
        check(total['nD']==total['nH']==N and total['lost']==875,'denominators')
        for g,row in zip(['all']+G,[total]+groups):
            ref=tr[l,'sample','0.5'] if g=='all' else risk[l,g]
            c,a=row['lost'],row['D_defer']
            check(c+row['avoided']==a,'defer decomposition')
            for k,field in [('nD','nD'),('nH','nH'),('H_alarms','H_alarm'),('D_alarms','D_alarm'),
                         ('D_rods','D_list_slots'),('lost','lost_correct'),('avoided','avoided_wrong'),
                         ('D_defer','D_defer'),('H_defer','saved_H')]:
                check(row[k]==int(ref[field]),(l,g,k))
            for k in 'HD':
                check(sum(row[k+'_len'+str(i)] for i in (1,2,3))==row[k+'_alarms'],'lengths')
            vals={k:row[k] for k in ('nH','H_alarms','H_defer','H_rods','H_len1','H_len2','H_len3','H_defer_rods',
                        'nD','D_alarms','D_defer','D_rods','D_len1','D_len2','D_len3','D_defer_rods','lost','avoided')}
            delta=(row['C_delta']+row['W_delta'])/row['nD']
            near(delta,ref['delta_H4_D']);near(row['H_delta']/row['nH'],ref['delta_H4_H'])
            costs.append(dict(design=l,g=g,family=strata.get(g,'all'),**vals,lost_given_D_defer=ratio(c,a),
               lost_over_D=c/row['nD'],defer_over_D=a/row['nD'],C_sum_um=row['C_delta'],W_sum_um=row['W_delta'],
               H_sum_um=row['H_delta'],C_mean_D_um=row['C_delta']/row['nD'],W_mean_D_um=row['W_delta']/row['nD'],
               D_mean_delta_um=delta,H_mean_delta_um=row['H_delta']/row['nH']))
        for k,name in [('C','D_defer_correct'),('W','D_defer_wrong'),('H','H_defer')]:
            near(total[k+'_delta'],tails[l,name]['vs4_delta_sum'])
        valid=[r for r in groups if r['D_defer']]
        def avg(f): return math.fsum(map(f,groups))/len(groups)
        pooled=total['lost']/total['D_defer']
        mean_of_ratios=avg(lambda x:x['lost']/x['D_defer']) if len(valid)==len(groups) else None
        num=avg(lambda x:x['lost']/x['nD'])
        div=avg(lambda x:x['D_defer']/x['nD'])
        x=tr[l,'graph30','0.5']
        near(num,-float(x['delta_D_right']));near(div,x['D_defer_rate'])
        den.append(dict(design=l,nD=total['nD'],D_defer=total['D_defer'],lost=total['lost'],
            pooled=pooled,graph_equal_loss_rate=num,graph_equal_defer_rate=div,conditional_after_graph_sampling=num/div,
            mean_of_graph_conditionals=mean_of_ratios,graphs=len(groups),nonempty=len(valid),
            over_half=sum(2*y['lost']>y['D_defer'] for y in valid),
            at_half=sum(2*y['lost']==y['D_defer'] for y in valid),
            min_D_defer=min(y['D_defer'] for y in groups),max_D_defer=max(y['D_defer'] for y in groups)))
        for weight in ('sample','graph30'):
            a,b,c,z=[tr[l,weight,q] for q in ('4','0.5','0.05','never')]
            def v(rec,key):return float(rec[key])
            orig,strict,zero=[v(y,'R_1pct') for y in [a,b,z]]
            hd=.99*(v(b,'H4_H')-v(a,'H4_H'));dd=.01*(v(b,'H4_D')-v(a,'H4_D'))
            near(hd+dd,strict-orig); near(strict-zero,b['R_1pct_minus_never'])
            if weight=='graph30':
                near(hd,.99*avg(lambda y:y['H_delta']/y['nH']))
                near(dd,.01*avg(lambda y:(y['C_delta']+y['W_delta'])/y['nD']))
            else:
                near(hd,.99*total['H_delta']/N);near(dd,.01*(total['C_delta']+total['W_delta'])/N)
            contrast.append(dict(design=l,weight=weight,H4_mix_4=orig,H4_mix_05=strict,H4_mix_never=zero,
                H_contribution=hd,D_contribution=dd,minus4=strict-orig,minus_never=strict-zero,
                pct_vs4=100*(strict/orig-1),pct_vs_never=100*(strict/zero-1),
                H_write_rate_ratio=v(a,'H_write_rate')/v(b,'H_write_rate'),
                H4_H_ratio=v(a,'H4_H')/v(b,'H4_H'),pstar_4_over_005=v(a,'p_star')/v(c,'p_star')))
    return {k+'.csv':emit(v) for k,v in [('defer_by_graph',costs),('denominators',den),('overlap',joint),
             ('paired_keys',union),('list_examples',examples),('contrasts',contrast)]}

def main(make):
    t=time.perf_counter()
    start=now()
    proc=psutil.Process()
    threads=proc.num_threads()
    LOG.clear()
    for n in ['cost.py','versions.py','replay11.py','plan.md']:
        read(W/n,None,'code_or_design')
    pins,records=audit()
    out=tabulate(pins)
    out['registrations.csv']=emit(records)
    out['sources.csv']=emit([{k:v for k,v in r.items() if k!='at'} for r in LOG])
    mem=proc.memory_info()
    end=proc.num_threads()
    rec=dict(start=start,finish=now(),python=sys.version,elapsed=time.perf_counter()-t,
             threads_before=threads,threads_after=end,threads_unchanged=threads==end,
             peak_bytes=getattr(mem,'peak_wset',mem.rss),role='archive counts only, no BLAS or inference')
    check(threads==end==1 and rec['peak_bytes']<4*2**30 and rec['elapsed']<900,'resource limit')
    if make:
        out['access.csv']=emit(LOG)
        out['run.json']=enc(dict(**rec,outputs={k:sha(v) for k,v in out.items()}))
        check(all(not (W/k).exists() for k in out),'already built')
    for name,b in out.items():
        if make:
            with (W/name).open('xb') as f:f.write(b)
        check((W/name).read_bytes()==b,'data mismatch '+name)
    print('PASS two frozen policies, 120000 matched cases and',len(LOG),'source reads',round(rec['elapsed'],3),'s')
if __name__=='__main__':
    check(sys.argv[1:] in ([],['--build']),'usage')
    main(bool(sys.argv[1:]))
