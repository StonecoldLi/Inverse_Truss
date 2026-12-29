"""Verify published rows and package payloads without importing torch or a solver.
No external files are read beyond the specified root. SHA checks protect against
accidental corruption within a copy, not intentional alteration of a manifest.
"""
import argparse,hashlib,csv,json,math,statistics as st
from collections import defaultdict,Counter
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def run(root=here,out=None,mode='auto',skip_hash=False):
    root=root.resolve();res=root/'results';marks=[]
    def ok(name,good,observed=''):
        marks.append(dict(test=name,status='OK' if good else 'FAIL',observed=observed))
        if not good:raise AssertionError((name,observed))
    def rows(n):return read(res/(n+'.csv'))
    def first(n,**kw):
        z=[r for r in rows(n) if all(r[k]==str(v) for k,v in kw.items())]
        if len(z)!=1:raise AssertionError((n,kw,len(z)))
        return z[0]
    def info(n):return json.loads((res/(n+'.json')).read_text(encoding='utf-8-sig'))
    manifest=root/'SHA256.csv'
    if not skip_hash and manifest.is_file():
        names=set()
        for r in read(manifest):
            p=(root/r['path']).resolve()
            if root not in p.parents or p in names or not p.is_file() or p.stat().st_size!=int(r['bytes']) or sha(p)!=r['sha256']:
                raise AssertionError('Missing or changed file '+r['path'])
            names.add(p)
        ok('Package file digests',len(names)>0,len(names))
    if mode=='hash':
        ok('Package has a manifest',manifest.is_file() and not skip_hash)
    if mode=='auto':
        mode='full' if (res/'summary/stations.csv').exists() and (res/'summary/selected.csv').exists() else (
             'accuracy' if (res/'summary/stations.csv').exists() else 'quick' if (res/'examples/index.csv').exists() else 'timing')
    if mode=='timing' and (res/'summary/joint_time.csv').exists() and not (res/'time_field/raw.csv').exists():mode='joint_time'
    if mode=='timing' and (res/'summary/joint.csv').exists() and not (res/'time_field/raw.csv').exists():mode='joint'
    if mode=='timing' and (res/'truss_change/summary.csv').exists():mode='truss'
    if mode=='timing' and (res/'transfer_audit/summary.csv').exists():mode='jacobian'
    if mode=='timing' and (res/'route_test/tests.csv').exists():mode='guard'
    if mode=='timing' and (res/'sequence/summary.csv').exists() and not (res/'time_field/raw.csv').exists():mode='sequence'
    if mode=='timing' and (res/'pair_contrast/summary.csv').exists():mode='contrast'
    if mode=='timing' and (res/'pressure_stats/summary.csv').exists():mode='pressure'
    if mode=='timing' and (res/'pressure_link/fields.csv').exists():mode='load_transfer'
    if mode in ('quick','accuracy','full'):
        test='test_release' if (res/'test_release/checks.csv').is_file() else 'checks'
        cc=list(rows(test+'/checks'))
        ok('Regression checks',len(cc)>=34 and all(r['result']=='OK' for r in cc),len(cc))
        ex=list(rows('examples/index'));e={r['name']:r for r in ex}
        ok('Example list',len(e)==len(ex) and len(e)>=6,len(e))
        for name in e:
            u=info('examples/'+name+'/summary')
            if u.get('input_sha'):
                ok('Example input '+name,sha(root/'inputs/examples'/(e[name]['input']+'.json'))==u['input_sha'])
        ok('G26 joint versus control',int(e['loss']['hits'])==30 and int(e['loss']['misses'])==2 and int(e['loss_checked']['misses'])==0)
        a=first('examples/loss_guard/envelopes',member=21,sign='C')
        ok('Open control uncertainty',a['interval_decision']=='open' and a['control']=='C07' and a['FE_control']=='C05' and abs(float(a['regret_N'])-4.4854373)<1.e-5)
        v=float(first('examples/small/nodes',load='C06',node=127)['duz_mm'])*1000.
        ok('G49 node 127, micrometres',abs(v+.55557590)<1.e-6,v)
        tt=list(rows('mapdl/total'))
        ok('ANSYS solution counts',(len(tt),len(set(r['job'] for r in tt)))==(28,8) and all(int(r['warnings'])==0 for r in tt),len(tt))
        ok('ANSYS input and response',max(float(r['load_rel']) for r in tt)<1.e-12 and max(float(r['native_rel']) for r in tt)<1.e-6)
        ok('ANSYS output digests',all(sha(root/'inputs/mapdl'/r['job']/r['file'])==r['hash'] for r in rows('mapdl/hashes')))
        more=list(rows('local_mapdl/total'))
        all_jobs=tt+[a for a in more if a['job']!='g49h']
        ok('Additional APDL local jobs',len(more)==16 and len(set(r['job'] for r in all_jobs))==11 and len(all_jobs)==40 and not sum(int(r['warnings']) for r in all_jobs))
        ok('Additional APDL digests',all(sha(root/'inputs/local_mapdl'/r['job']/r['file'])==r['hash'] for r in rows('local_mapdl/hashes')))
        ok('Independent localized increments',len(list(rows('local_mapdl/delta')))==12 and max(max(float(r[k]) for k in ('local_err_m','remote_m')) for r in rows('local_mapdl/delta'))<1e-12)
        q4=first('local4/increments',load='C06')
        ok('Single-node displacement only',q4['node']=='2' and abs(float(q4['duZ_um'])+.506403072892)<1.e-7 and abs(float(q4['duX_um'])+.937533008183)<1.e-7 and max(float(r['max_error_du_m']) for r in rows('local4/checks'))<1.e-12)
        for opt in ('sensor_small','sensor_mix','sensor_fallback'):
            q=info(opt+'/summary')
            ss=list(rows(opt+'/readings'))
            confirmed=(opt!='sensor_fallback')
            ok('Station query '+opt, len(ss)==48 and bool(q['conditional_acceptance'])==confirmed and (
               (q['steps_accepted']==2 and not q['bound_violations'] and q['max_error_um']<=q['tolerance_um']) if confirmed else
               q['source']=='refined_FE' and q['peak_cap_um'] is None and not q['conditional_acceptance']),q['max_error_um'])
        for opt in ('small','mix','fallback'):
            z=info('bound_'+opt+'/summary')
            ss=list(rows('bound_'+opt+'/bounds'))
            ok('Integer residuals '+opt, z['inverse_defect_inf']<1 and len(ss)==z['rows']==z['reported_pass']==48 and
               max(float(t['reported_max_error_um']) for t in ss)<=z['tolerance_um'])
        ok('Reference disagreement located',z['second_solve_exceeds']==7 and z['reported_max_upper_um']<5.1e-14 and z['second_solve_max_lower_um']>3.49e-10)
        ok('G108 binary64 field',info('bound_weak/summary')['at_1e_7']['pass']==6)
        ok('Point and state reassembly',max(float(r['abs_m']) for r in rows('recurrent/checks'))<1.e-12)
        s=info('point_band/summary');p=info('point_fe/summary')
        ok('Public positions interface',s['max_error_um']<.01 and p['max_error_um']<1.e-6 and s['within_numeric_bound'],s['chosen'])
    if mode in ('accuracy','full'):
        train=set(r['tag'] for r in rows('fit/train'));dev=set(r['tag'] for r in rows('load/linearity'))
        ok('Training/development parents',len(train)==130 and len(dev)==30 and not train&dev)
        key=min(int(x['n']) for x in rows('selection/length') if int(x['pass_rule']))
        ok('Selection rule',key==24,key)
        ok('Raw diagnostic size',sum(1 for r in rows('load/scores'))==49980)
        ok('Corrected linearity diagnostics',max(float(q[k]) for q in rows('load/linearity') if q['arm'] in ('Aug','F24','GNN') for k in q if k.endswith(('difference','superposition')))<1.e-7)
        cer=[x for x in rows('bounded/certificate') if x['arm']=='weights']
        ok('Polynomial subintervals',len(cer)==128 and all(int(x['checked']) for x in cer))
        heads=list(rows('bounded_test/models'))
        ok('Spectral checks',len(heads)==116 and min(float(x['lifted_min_chol']) for x in heads)>0.)
        count=defaultdict(int);v=defaultdict(list)
        for r in rows('bounded_test/scores'):
            if int(r['step'])!=1 or r['arm'] not in ['weights','standard']:continue
            if r['arm']=='weights':count['n']+=1;count['ok']+=int(r['joint'])
            if r['group'] in ('orig_ID','orig_large') and int(r['slot']) in (*range(42,46),*range(54,66)):
                v[r['arm']].append(float(r['E']))
                count[r['arm']]+=int(r['joint'])
        ok('Local and complex cases',count['weights']==count['standard']==480,dict(count))
        ok('All diagnostics, once',count['n']==count['ok']==2341)
        ok('Mean local E',abs(st.mean(v['weights'])-.000559)<1.e-6 and abs(st.mean(v['standard'])-.000617)<1.e-6,st.mean(v['weights']))
        q=list(rows('reliability/interval'))
        ok('Control losses retained',sum(int(r['losers']) for r in q if int(r['step'])==1)==14 and
            not any(int(r['losers']) for r in q if int(r['step'])>1) and not any(int(r['unflagged']) for r in q))
        dd=[r for r in rows('summary/total_vs_delta') if r['method']=='F24x4']
        ok('Totals versus differences',[sum(int(r[k]) for r in dd) for k in ['total_ok','also_active','increment_fail']]==[900,889,22])
        total=Counter();joint=Counter();active=Counter();capfail=0
        for r in rows('bounded_test/states'):
            s=int(r['step']);total[s]+=1
            capfail+=int(float(r['EKerr'])>float(r['EKcap']))
            if all(int(r[c+'_active']) for c in 'uNR'):
                active[s]+=1
                joint[s]+=int(max(float(r[c+'_rel']) for c in 'uNR')<=.02)
        ok('Bounded increments',all(total[s]==12750 and active[s]==11898 for s in (1,2,4)) and
           [joint[s] for s in (1,2,4)]==[10309,11770,11898] and capfail==0,dict(joint))
        count=Counter();cases=set();nr=0;f=Counter();ids=set()
        for r in rows('refined/checks'):
            nr+=1;cases.add((r['g'],r['slot'],r['level']))
            for k in 'uNR':
                if int(r[k+'_active']):
                    count[k]+=1
                    if float(r[k+'_update_rel'])>1e-7:f[k]+=1;ids.add(r['g'])
        ok('State count and nonweak channels',nr==12750 and len(cases)==3000 and [count[k] for k in 'uNR']==[12606,12680,11951],dict(count))
        ok('Retained small reactions',f['u']==f['N']==0 and f['R']==7 and ids=={'G108'},dict(f))
        d=list(rows('check108/high_precision'))
        ok('Stored-coefficient high precision',len(d)==8 and max(float(r['R_iterative_rel']) for r in d)<1.e-14)
        ok('Prescribed signal size',all(int(first('signals/counts',family='all',rate=35,axis='XYZ',d=k)['below1_norm'])==n for k,n in [(0.001,49215),(0.1,4023)]))
        ok('All members',sum(1 for r in rows('signals/members'))==54790)
        ok('Offline viewer',info('viewer/check')['cases']==256 and info('viewer/check')['max_um']<1e-6)
        ok('Offline viewer with analytic zeros',info('viewer/check')['local_cases']==224 and info('viewer/check')['local_max_um']<1.e-6)
        html=root/'single-member.html'
        if not html.is_file():html=root/'第3章_单杆折减与测点位移_交互算例.html'
        ok('Offline viewer and checked data',sha(html)==info('viewer/check')['sha'])
        e=next(rows('summary/endpoint'))
        ok('Single-node modes and rank',tuple(map(int,[e[k] for k in ['local','both','geometric_only','missing_members']]))==(524,308,216,188))
        ok('Simultaneous local changes',float(e['max_u_err_m'])<1.e-12 and float(e['max_R_err_N'])<1.e-6 and float(e['max_N_err_N'])<1.e-6)
        ok('Local derivative check',float(e['max_derivative_err_m'])<1.e-11)
        ok('Coordinate offset and gravity need fresh solution',float(first('local_limits/limits',member=4,load='C06',mode='G',move_mm=0)['obs_norm_um'])>28. and first('local_limits/limits',member=4,load='C06',mode='M',move_mm=1.0)['exact_geometric']=='0')
        for d0,counts in [(.1,[579,540,524,519]),(.001,[13166,13222,13233,13083])]:
            z=[int(first('summary/placement',scenario='pair',layout=t,d=d0)['weak']) for t in ['old','priority','greedy','add']]
            ok('Station layout '+str(d0),z==counts,z)
        ok('Reassembled point and uniform cases',len(list(rows('station/direct')))==40 and max(float(r[k]) for r in rows('station/direct') for k in ['point_max_err_m','uniform_max_err_m'])<1.e-12)
        a=[r for r in rows('summary/stations') if r['scope']=='all']
        ok('All five prescribed levels',len(a)==15 and all(int(r['bars'])==54790 and not int(r['fail01']) and not int(r['fail6']) for r in a))
        ok('Position and component bounds',all(not any(int(r[k]) for k in ('wrong','wrongstrict','unsafe99','badsel','holdout','missZ','missP','missR')) for r in a))
        w=next(r for r in a if r['s']=='2' and r['d']=='0.1')
        ok('Nonzero signal as well as location choice',int(w['safe99'])==54602 and int(w['unsafe99'])==0)
        ok('Fixed 1 kN vertical problem',int(w['positions'])==16722900 and int(w['best_below'])==52836 and int(w['uniform_below'])==54582 and int(w['best_zero'])==3 and int(w['num01'])==54790)
        same=list(rows('summary/same_prediction'))
        ok('No change of prediction in bound comparisons',len(same)==9 and all(int(c['equal'])==38250 for c in same))
        m=list(rows('summary/sensor_stats'))
        ok('Measurement and global bounds',len(m)==9 and not any(int(v[k]) for v in m for k in v if k in ['row_miss','energy_miss'] or k.endswith('_miss') or 'false' in k))
        ok('All requested components',all(int(a['channels'])==5307300 for a in m if a['sample']=='all'))
        ok('Measurement absolute bounds',all(int(first('summary/sensor_absolute',sample='all',tol=.01,step=j)['via_rows'])==n for j,n in [(1,4451),(2,11153),(4,12750)]))
        q=first('summary/sensor_steps',sample='all',tol=.01)
        ok('Stopping based only on upper limits',[int(q['blocks_'+s]) for s in ('one','two','four','open')]==[598,1728,674,0] and not int(q['false_accept']))
        r=first('summary/confirm',sample='all')
        ok('Extra iteration checks previous step',int(r['n'])==12750 and int(r['common'])==int(r['new2'])==11898 and int(r['new7'])==11362 and
            all(int(r[k])==0 for k in r if k.startswith(('miss_','false'))))
        ok('Fourth iteration unchanged',all(not int(v['changed']) for v in rows('summary/confirm_repeat')))
        ok('Five unresolved reactions isolated',len(list(rows('summary/confirm_cases')))==5 and all(v['g']=='G108' for v in rows('summary/confirm_cases')))
        ok('Rational checks and comparison',info('arithmetic_test/rational')['combinations']==24 and
            len(list(rows('arithmetic_test/comparison')))==48 and all(float(z['low'])<=float(z['stored60'])<=float(z['high']) for z in rows('arithmetic_test/comparison')))
        mods=list(rows('arithmetic/models'))
        ok('Inverse defect for fixed coefficients',len(mods)==40 and max(float(z['inverse_defect_inf']) for z in mods)<1.)
        ok('Fixed input audit rows',sum(sum(1 for t in rows('arithmetic/models/'+m['g'])) for m in mods)==12750)
        ok('All nonweak increments in arithmetic checks',all(int(first('summary/arithmetic',method=a,channels='uNR')['pct2_yes'])==11898 for a in ('update','refined','graph4')))
        ok('Mixed precision and double arithmetic',int(first('summary/arithmetic',method='refined',channels='uNR')['tight_yes'])==11898 and
              int(first('summary/arithmetic',method='update',channels='R')['tight_no'])==7)
        ok('Recreated original changes',all(not any(int(z[k]) for k in ['D_changed','G_changed','group_mismatch','earlier_upper_fail','earlier_upper_open'])
             and int(z['earlier_upper_pass'])==12750 for z in rows('summary/arithmetic_audit')))
        ok('All graph thresholds for fixed binary input',int(first('summary/arithmetic',method='graph4',channels='uNR')['tight_no'])==146)
    if mode in ('timing','full'):
        for ex,n in [('field',30),('moving',30),('state',40),('catalog',40),('dual',40),('e2e',30),('selected',40)]:
            seen=defaultdict(set);groups=set()
            for r in rows('time_'+ex+'/raw'):
                groups.add(r['g']);seen[tuple(r[k] for k in ('tag','scenario','stage','batch','rank','output','method'))].add(r['cycle'])
            ok('At least seven paired rounds '+ex,len(groups)==n and min(len(a) for a in seen.values())>=7,len(groups))
        for ex in ['dual','selected']:
            v=list(rows('time_'+ex+'/checks'))
            ok('All catalog increments '+ex,len(v)==160 and all(int(r['ok'])==1 for r in v),len(v))
        ok('Symbolic cancellations',len(list(rows('time_selected/cancellation')))==12 and max(float(r['maxerr']) for r in rows('time_selected/cancellation'))<1e-11)
        for k in ('selected','dual','block'):
            ok('Public catalog '+k,max(float(r['abs_m']) for r in rows('recurrent_'+k+'/checks'))<1.e-12)
    if mode in ('joint','quick','full'):
        cases=list(rows('joint_test/checks'));jumps=list(rows('joint_test/finite'))
        ok('Joint query checks',len(cases)==22 and all(z['result']=='OK' for z in cases) and
           len(jumps)==120 and max(float(z['max_m']) for z in jumps)<1.e-8)
        frac=list(rows('row_test/solves'))
        ok('Exact small output systems',len(frac)==32 and all(float(z['peak_m'])<=float(z['bound_m']) and not int(z['false_accepted']) for z in frac))
        for arm in ('fe','band'):
            s=info('joint_'+arm+'/summary')
            ok('Public combined query '+arm,s['verified'] and s['components']==8 and s['column_count']==20 and len(list(rows('joint_'+arm+'/derivatives')))==480)
            q=info('joint_check_'+arm+'/summary')
            ok('Saved measurement increments '+arm,q['verdicts']['pass']==5 and q['inverse_defect_inf']<1 and
               max(float(z['max_error_high_um']) for z in rows('joint_check_'+arm+'/cases'))<=.01)
    if mode in ('joint','full'):
        for key,n in [('joint',10),('columns',17)]:
            base=key+'_cases/'
            ok('All query arms '+key,len(list(rows(base+'models')))==n*30 and not info(base+'failures'))
            ok('All measurement outputs '+key,sum(sum(1 for z in rows(base+'scores/G'+str(j))) for j in range(25,55))==n*11520)
            score=[z for z in rows('summary/'+key) if z['scope']=='all']
            ok('Paired ranges '+key,len(score)==n and all(int(z['n'])==int(z['active'])==11520 and int(z['Jactive'])==117447 for z in score))
        for k,p,v in [('joint','other',12),('joint','direct',11520),('joint','aligned',11520),('joint','band2',11520),('columns','trained2',11520)]:
            r=first('summary/'+k,scope='all',arm=p)
            ok('Joint increment '+p,int(r['pass_rel'])==v and (v==12 or (int(r['pass_abs'])==v and int(r['Jpass'])==117447)))
        a=first('summary/columns',scope='all',arm='trained2')
        b=first('summary/columns',scope='all',arm='trained4')
        ok('Totals and increments remain distinct',int(a['after01'])==9938 and int(a['before01'])==9940 and int(b['after01'])==11520)
        a=first('summary/columns',scope='all',arm='warm2',seed=11)
        b=first('summary/columns',scope='all',arm='warm2',seed=29)
        ok('GNN initialization exceptions',int(a['pass_abs'])==11508 and int(b['Jpass'])==117439)
        inv=list(rows('row_audit/cost'))
        ok('Dual coefficients and archived changes',len(inv)==30 and max(float(z['inverse_defect_inf']) for z in inv)<1 and all(
           sha(res/'columns_cases/delta'/(z['g']+'.npz'))==z['increments_sha'] for z in inv))
        arr=list(rows('row_audit/audit'))
        ok('Posterior bounds for all saved joint increments',len(arr)==18 and all(int(z['n'])==11520 and int(z['mismatch'])==0 and int(z['open'])==0 for z in arr))
        branch=root/'variable-response.html'
        if not branch.is_file():branch=root/'第3章_变荷载与多杆折减_交互算例.html'
        iv=info('joint_view/checks')
        ok('Interactive G49 joint experiment',iv['arms']==7 and iv['cases']==384 and sha(branch)==iv['sha'] and
            len(list(rows('joint_view/data_check')))==2688 and float(iv['coefficients_peak_delta_m'])<1.e-14)
        ok('Two steps, output-only bounds',int(first('row_audit/audit',arm='trained2_0')['inside'])==11520)
    if mode in ('joint_time','full'):
        for k,n in [('joint',2580),('columns',270)]:
            groups=defaultdict(set)
            for z in rows('time_'+k+'/raw'):
                groups[tuple(z[v] for v in ('g','output','scenario','stage','batch','method'))].add(z['cycle'])
            ok('Seven paired rounds '+k,len(groups)==n and min(len(a) for a in groups.values())>=7)
        sc=list(rows('time_joint/checks'))
        ok('Paired timing outputs',len(sc)==2400 and max(float(z[k] or 0) for z in sc for k in ('before_m','delta_m','after_m','jac_m'))<1.e-11)
        ok('Direction setup matches stored calculations',len(list(rows('time_columns/checks')))==240 and
           max(float(z['peak_m']) for z in rows('time_columns/checks'))<1.e-11)
        ok('Individual dual timings',len(list(rows('summary/joint_time_models')))==1200)
    if mode in ('truss','full'):
        sub=list(rows('truss_change/subjects'))
        ok('34 trusses in 22 development parent groups',len(sub)==34 and len({v['parent'] for v in sub})==22)
        ok('Box-truss pairs use the same force inputs',all(len({v['hash_forcing'] for v in sub if v['parent']==p})==1 for p in set(v['parent'] for v in sub)))
        data=list(rows('truss_change/models'));fails=[a for a in data if int(a['retry'])]
        ok('Original energy check and retry reported separately',len(data)==680 and len(fails)==20 and len({v['model'] for v in fails})==8 and
              all(v['arm']=='warm1' and float(v['original'])>1.e-7 and float(v['second'])<1.e-7 for v in fails),len(fails))
        ok('Truss projection after optional second step',all(float(v['second'])<=1.e-7 for v in data) and not info('truss_change/failures'))
        a=[a for a in rows('truss_change/summary') if a['group']=='all']
        ok('Eight measured components under four-member changes',len(a)==20 and
           all((v['n'],v['active'],v['Jactive'])==('8704','8692','98537') for v in a))
        ok('Truss displacement enclosures vs separate reassembly',all(v['verified']==v['pass_abs'] and int(v['undecided'])==int(v['mismatch'])==0 and
           int(v['verified'])+int(v['exceeds'])==8704 for v in a))
        ok('Common truss outcomes',all(u['completing_models']=='26' and u['n']=='6656' for u in rows('truss_change/common') if u['group']=='all'))
        chk={r['arm']:r for r in a if r['seed']=='0'}
        ok('Truss displacement channels and relative increments',all(chk[k]['pass_rel']==m and chk[k]['raw_failed_queries']=='0' for k,m in (
             ('aligned','8692'),('trained2','8691'),('trained4','8692'),('other','114'))))
        ok('Truss four corrections and Jacobian',chk['trained4']['Jpass']=='98537' and chk['trained4']['pass_abs']=='8704')
        x=first('truss_change/scores/G106',arm='trained2',kind='pair',mode='pure',row=23)
        y=first('triangle_check2/decisions',field='increment')
        z=first('triangle_check4/decisions',field='increment')
        ok('G106 passes absolute and fails relative with two passes',abs(float(x['rel'])-.1265221)<1.e-6 and y['relative']=='exceeds' and y['absolute']=='pass' and
                 .126<float(y['relative_lower'])<=float(y['relative_upper'])<.127 and z['relative']=='pass')
        ok('G106 Jacobian and query reconstruction',all(len(list(rows('triangle_check'+s+'/decisions')))==15 and
             info('triangle'+s+'/summary')['input_sha']==sha(root/'inputs/examples/G106_2.json') for s in ['1','2','4']))
    if mode in ('jacobian','full'):
        q=list(rows('transfer_test/rational'))
        ok('Rational displacements and derivatives enclosed',len(q)==360 and all(float(z['exact_difference'])<=float(z['radius']) and z['ok']=='1' for z in q))
        sub=list(rows('transfer_audit/cost'))
        ok('Fixed binary data and exact residual checks',len(sub)==30 and all(float(v['inverse_defect_inf'])<1 and
            float(v['reload_delta_m'])<1.e-14 and sha(res/'columns_cases/delta'/(v['g']+'.npz'))==v['case_sha'] for v in sub))
        ok('Joint displacement inputs and sensor Jacobians',all(int(v['checks'])==2304 and v['pairs_with_different_result']=='0' for v in sub))
        q={r['arm']:r for r in rows('transfer_audit/summary')}
        ok('Six computational paths, all magnitudes classified',len(q)==6 and all(v['n']=='11520' and v['active']=='11520' and
              v['Jactive']=='117447' and int(v['Jactive'])+int(v['Jweak'])==138240 and all(int(v[t])==0 for t in
              ['Jopen','Junknown','Jabs_undecided','disagreement','rel_open','delta_open','after_open','before_open']) for v in q.values()))
        a=q['trained2_0'];b=q['trained4_0']
        ok('Absolute displacement and relative increment are different tests',
            a['before_pass']=='9940' and a['after_pass']=='9938' and a['delta_pass']==a['rel_pass']=='11520' and a['Jpass']=='117447')
        ok('Four corrections and absolute displacement',b['after_pass']==b['before_pass']==b['delta_pass']==b['rel_pass']=='11520')
        ok('Failed sensitivities kept',q['warm2_29']['Jfail']=='8' and q['trained1_0']['Jfail']=='749')
        a=first('output_html/decisions',field='increment');b=first('output_html/decisions',field='altered')
        ok('Exported G49 query checked',a['absolute']=='pass' and b['absolute']=='exceeds' and float(a['abs_upper_m'])<1.08e-10
            and len(list(rows('output_html/decisions')))==15)
    if mode in ('guard','full'):
        a=list(rows('route_test/tests'))
        cases={r['test']:r for r in a}
        ok('Automatic output checks',len(cases)==9)
        results={'relative':'band4','absolute':'band1','all':'band4','weak':'','redirect':'fe',
           'too_strict':'','direct':'fe','station_inc':'band2','station_all':'band4'}
        ok('Choice depends on desired output and threshold',all(cases[k]['selected']==v for k,v in results.items()))
        for r in a:
            test=r['test']
            dec=info('route_test/'+test+'/decision')
            attempts=list(rows('route_test/'+test+'/attempts'))
            ok('Guard '+test,len(attempts)==dec['attempts'] and dec['accepted']==bool(results[test])
               and (dec['selected'] or '')==r['selected'] and r['decision']==dec['decision']
               and sum(z['accepted']=='True' for z in attempts)==int(dec['accepted']))
        ok('Tight tolerance remains exceeded and weak output remains weak',cases['too_strict']['decision']=='exceeds'
           and cases['weak']['decision']=='weak_signal')
    if mode in ('sequence','full'):
        a=list(rows('menu_test/checks'))
        ok('Finite load dictionary and force table API',len(a)==8 and sum(int(z['n']) for z in a)==420 and
           max(float(z[k]) for z in a for k in ('u0','du','u1','J'))<1.e-11)
        ok('Finite load dictionary selection',first('menu_test/checks',g='G49',method='auto')['used']=='stations'
           and first('menu_test/checks',g='G106',method='auto')['used']=='loads')
        a=list(rows('sequence/input_hash'))
        ok('Fresh requests for all models',len(a)==90 and
            all(sha(res/'sequence'/'inputs'/(z['g']+'_'+z['menu']+'.npz'))==z['sha256']
                and z['count']=='1024' and int(z['unique'])==(int(z['menu']) or 1024) for z in a))
        a=list(rows('sequence/checks'))
        ok('Output agreement across actual sequences',len(a)==480 and all(z['passed']=='1' for z in a)
           and max(float(z[k]) for z in a for k in ('initial','increment','after','separate'))<=1e-11)
        series=defaultdict(list)
        for r in rows('sequence/raw'):
            series[r['g'],r['menu'],r['output'],r['method'],r['cycle']].append((int(r['prefix']),float(r['ms'])))
        ok('Repetition and cumulative times',len(series)>=480*7 and all(len(v)==33 and [x[0] for x in v]==list(range(33))
           and v[0][1]>0 and all(u[1]<w[1] for u,w in zip(v,v[1:])) for v in series.values()))
        pairs=list(rows('sequence/models'))
        ok('Sequence comparisons within models',len(pairs)==30*33*14 and
           all(abs(float(r['ratio'])-float(r['first_ms'])/float(r['second_ms']))<1.e-12 for r in pairs))
        by=defaultdict(list)
        for r in pairs:by[tuple(r[k] for k in ['menu','output','batches','before','after'])].append(float(r['ratio']))
        a=list(rows('sequence/summary'))
        ok('Sequence summary median and counts',len(a)==len(by)==462 and all(
           (lambda s:len(s)==30 and st.median(s)==float(z['ratio']) and sum(q>1 for q in s)==int(z['faster']))
           (by[tuple(z[k] for k in ['menu','output','batches','before','after'])]) for z in a))
    if mode in ('contrast','full'):
        v=list(rows('pair_test/fraction'))
        ok('Fraction solve of two states',len(v)==105 and sum(int(a['methods']) for a in v)==375
             and all(a['clear']=='1' for a in v))
        for sub,ln in [('contrast_position',6),('contrast_degree',8),('contrast_triangle',8)]:
            r=info(sub+'/overview');m=list(rows(sub+'/methods'));z=list(rows(sub+'/readings_um'))
            ok(sub+' outputs',r['mode']=='M' and len(z)==16 and len(m)==ln and not r['warnings'] and
              r['gap_norm_um'][0]>0 and r['gap_norm_um'][0]<=r['gap_norm_um'][1] and
              'update' in {a['method'] for a in m} and
              all(a['gap_rel_status'] in ('pass','exceeds','weak','open') for a in m))
            v0=math.sqrt(math.fsum(float(u['gap_ref'])**2 for u in z))
            ok(sub+' signed gap',abs(v0-r['gap_norm_um'][0])<=1.e-12*max(v0,1.) and all(
               math.isclose(float(q['B_ref'])-float(q['A_ref']),float(q['gap_ref']),rel_tol=1.e-9,abs_tol=1.e-8) for q in z))
        cfg=list(rows('pair_contrast/structures'));nominal=[m['g'] for m in cfg]
        ok('Pair model inventory',len(cfg)==len(set(nominal))==40 and all(m['Z']=='8' and int(m['covered'])==1
             and float(m['inverse_defect_inf'])<1 and len(set(m['members'].split()))==12 for m in cfg))
        vals=defaultdict(Counter);totals=Counter();valid=True
        primary=['tangent','total','update','trained1','trained2','trained4']
        for item in cfg:
            g=item['g'];members=item['members'].split();seen=set()
            ss=list(rows('pair_contrast/states/'+g))
            valid=valid and len(ss)==144 and len({(r['output'],r['j'],r['drop']) for r in ss})==144
            for r in rows('pair_contrast/pairs/'+g):
                k=r['kind'];a,b=map(int,(r['slotA'],r['slotB']));out0=r['output']
                i,j=float(r['dA']),float(r['dB'])
                key=(k,out0,a,b,i,j)
                valid=valid and r['g']==g and key not in seen and out0 in ('vertical8','xyz35') and (
                    (k=='position' and i==j and i in (.0001,.001,.01,.10,.25) and 1<=a<b<=12)
                    or (k=='degree' and a==b and 1<=a<=12 and i==.1 and j==.1001))
                seen.add(key)
                valid=valid and members[a-1]==r['memberA'] and members[b-1]==r['memberB'] and (
                     0<=float(r['norm_lo_um'])<=float(r['norm_hi_um']) and float(r['radius_um'])>=0)
                totals[k,out0]+=1
                for m in (primary if k=='position' else primary+['at_a','direct_gap']):
                    h=vals[out0,k,m]
                    active=r['active']=='1'
                    h['n']+=1;h['active']+=active;h['signal_open']+=r['active']=='0'
                    h['noise_below']+=r['below_noise']=='1';h['noise_above']+=r['below_noise']=='-1'
                    h['noise_open']+=r['below_noise']=='0'
                    h['absolute']+=r[m+'_absolute']=='1';h['relative']+=r[m+'_relative']=='1'
                    h['rel_open']+=r[m+'_relative']=='0';h['abs_open']+=r[m+'_absolute']=='0'
                    valid=valid and active==bool(r[m+'_relative'])==bool(r[m+'_rel'])
                    if m in primary:
                        h['separate']+=r[m+'_separate']=='1'
                        h['separate_open']+=r[m+'_separate']=='0'
                        h['gap_ok_separate_fail']+=r[m+'_relative']=='1' and r[m+'_separate']=='-1'
                        h['both_but_gap_fail']+=r[m+'_relative']=='-1' and r[m+'_both_rel']=='1'
            valid=valid and len(seen)==684
        ok('Unique state pairs per model',valid and len(totals)==4 and all(
           v==(13200 if k=='position' else 480) for (k,out0),v in totals.items()),sum(totals.values()))
        s=[t for t in rows('pair_contrast/summary') if t['sample']=='all' and t['dA']=='all']
        ok('All pair arithmetic counts',len(s)==len(vals)==28 and all(
            (lambda v: bool(v) and all(int(t[j])==n for j,n in v.items()))(vals[t['output'],t['kind'],t['arm']]) for t in s))
        ok('Per-model state contrasts',sum(1 for _ in rows('pair_contrast/per_model'))==1120)
    if mode in ('pressure','full'):
        s=list(rows('pressure_matrices/structures'));loads=list(rows('pressure_matrices/applied'))
        ok('Training count per fit',len(s)==260 and len(set(r['tag'] for r in s))==130 and
           all(r['tag'].startswith('train_') and r['n_loads']=='12' and int(r['n_critical'])>0 and
              r['covered']=='1' and max(abs(float(r[a])) for a in ('critical_check','full_check'))<1e-8 for r in s))
        bundle=defaultdict(list)
        for v in loads:bundle[(v['tag'],v['pattern'])].append([float(v['F'+k+'_N']) for k in 'xyz'])
        ok('Replaced load fields',len(bundle)==520 and set(k[0] for k in bundle)==set(v['tag'] for v in s) and all(
           len(z)==dict(upper=1,dipole=2,lower=1,eight=8)[k] and abs(sum(math.hypot(*u) for u in z)-1000.)<1.e-9
           and (k!='dipole' or all(x+y==0. for x,y in zip(*z))) for (t,k),z in bundle.items()))
        models=info('pressure_fit/coefficients');cert=list(rows('pressure_fit/certificate'));arms=set(models)
        ok('Fitted coefficients and Bernstein intervals',len(arms)==9 and len(cert)==9*128 and
            {v['arm'] for v in cert}==arms and len({(v['arm'],v['part']) for v in cert})==9*128 and all(
             v['checked']=='1' and -.005<=float(v['low'])<=float(v['high'])<=.005 for v in cert) and all(
              len(v['weights'])==24 and v['bern_peak']<=.005 for v in models.values()))
        ok('Fit controls on all development loads',not info('pressure_test/failures') and
           sum(1 for v in rows('pressure_test/models'))==116)
        offsets=defaultdict(list);totals=defaultdict(Counter);unique=set();valid=True
        for v in rows('pressure_test/responses'):
            pair=v['arm'],v['step']
            unique.add((v['model'],v['slot'],*pair))
            totals[pair]['n']+=1;totals[pair]['ok']+=int(v['joint'])
            isok=all(float(v[j])<=.02 and float(v[j+'_r2'])>=.99 for j in ['u','N','R'])
            valid=valid and (isok==bool(int(v['joint']))) and float(v['energy'])<.005**int(v['step'])+1.e-10
            if v['group'].startswith('orig'):
                slot=int(v['slot'])
                for k,flag in [('local',42<=slot<=45 or 54<=slot<=65),('regular',slot<30),
                               ('prior4',42<=slot<=45),('extra12',54<=slot<=65)]:
                    if flag:offsets[(k,*pair)].append(v)
        ok('Recomputed D and energy diagnostic',valid and len(totals)==18 and
           len(unique)==42138 and all(q['n']==2341 for q in totals.values()),len(unique))
        s0=[q for q in rows('pressure_stats/transfer') if q['set']=='all']
        ok('Nine approaches over two steps',len(s0)==18 and all(int(q['hits'])==totals[q['arm'],q['step']]['ok'] for q in s0))
        primary=[q for q in rows('pressure_stats/summary') if q['sample']=='all']
        valid=True
        for q in primary:
            vals=offsets[q['dataset'],q['arm'],q['step']]
            valid=valid and len(vals)==int(q['n']) and int(q['ok'])==sum(int(y['joint']) for y in vals)
            valid=valid and all(math.isclose(st.fmean(float(y[k]) for y in vals),float(q[k]),abs_tol=1.e-13) for k in
                ('E','u','N','R','under_N','over_N','mae_N'))
        ok('Pressure error from individual cases',valid and len(primary)==72)
        env=defaultdict(list)
        for v in rows('pressure_test/envelopes'):
            env[v['dataset'],v['arm'],v['step'],v['direction']].append(v)
        valid=True
        for q in primary:
            if q['dataset'] in ('local','regular'):
                for side in 'TC':
                    vals=env[q['dataset'],q['arm'],q['step'],side]
                    valid=valid and len(vals)==30 and sum(int(y['wrong']) for y in vals)==int(q[side+'_wrong']) and (
                         max(float(y['max_regret_N']) for y in vals)==float(q[side+'_maxloss_N']))
        ok('Force envelope errors and misses',valid and len(env)==72)
        if (res/'pressure_stats/cross.csv').exists() or mode=='full':
            s0=list(rows('pressure_stats/cross'))
            ok('Direct check against C controls',len(s0)==4 and all(q['n']=='2341' and q['joint_mismatch']=='0' and
              float(q['max_E'])<1.e-10 and float(q['max_under_N'])<1.e-5 for q in s0))
    if mode in ('load_transfer','full'):
        root0='pressure_transfer/'
        bands={'standard','old_avg_convex','mix_avg_convex','mix_bar_direct'}
        methods=info('pressure_fit/coefficients')
        for label,arm,n in [('replaced','mix_avg_convex',16),('combined','mix_bar_direct',16),('original','old_avg_convex',30)]:
            z=info('local_'+label+'/summary');cs=list(rows('local_'+label+'/cases'));en=list(rows('local_'+label+'/envelopes'))
            ok('Local-load example '+label,z['verified'] and z['coefficient_arm']==arm and z['total_hits']==n==len(cs)
             and z['coefficient_file_sha256']==sha(res/'pressure_fit/coefficients.json')
             and z['bernstein_upper']==methods[arm]['bern_peak']<.005 and len(en)==z['bars']*2
             and sum(x['hit']=='0' for x in en)==z['missed_control'] and not any(
                  x['hit']=='0' and x['interval_decision']=='strict' for x in en))
        field=defaultdict(list);stat=defaultdict(list);env=defaultdict(list)
        seen=set();cross=[];valid=True;unambiguous=True
        for j in range(25,55):
            g='G'+str(j)
            z=list(rows(root0+'models/'+g))
            valid=valid and len(z)==4 and {q['arm'] for q in z}==bands and all(float(q['ortho'])<=1e-7 and int(q['rank'])<=20 for q in z)
            cross.extend(int(q['cross']) for q in z)
            for cat,cnt in [('fields',1024),('stations',1536),('envelopes',80)]:
                a=list(rows(root0+cat+'/'+g))
                valid=valid and len(a)==cnt
                for v in a:
                    code=(g,cat,v['arm'],v['kind'],v.get('step'),v.get('mode'),v.get('sign'),v.get('row'))
                    seen.add(code)
                    valid=valid and v['g']==g and v['arm'] in bands
                    if cat=='fields':
                        field[v['arm'],v['step']].append(v)
                        ok_d=all(float(v[q])<=.02 and float(v[q+'_r2'])>=.99 for q in 'uNR')
                        valid=valid and ok_d==bool(int(v['joint']))
                    elif cat=='stations':
                        stat[v['arm']].append(v)
                        codes=v['J_by_candidate']
                        valid=valid and len(codes)==12 and codes.count('w')==int(v['Jweak']) and codes.count('+')==int(v['Jpass'])
                        unambiguous=unambiguous and '?' not in codes and v['active']=='1' and all(v[t]!='0' for t in ['before','delta','after','rel'])
                    elif v['kind']=='combined':env[v['arm'],v['step']].append(v)
        ok('Full field and observation inventory',len(seen)==30*(1024+1536+80) and valid and len(field)==8 and len(stat)==4,len(seen))
        ok('Two sensor controls use identical L values when supplied',sum(cross) in ([23040] if mode=='full' else [0,23040]),sum(cross))
        x=[q for q in rows('pressure_link/fields') if q['kind']=='combined']
        valid=len(x)==8
        for r in x:
            f=field[r['arm'],r['step']];s=env[r['arm'],r['step']]
            valid=valid and len(f)==3840 and len(s)==60 and int(r['hits'])==sum(int(v['joint']) for v in f)
            valid=valid and all(abs(float(r[k])-st.fmean(float(v[k]) for v in f))<1.e-12 for k in ('E','under_N','over_N'))
            valid=valid and int(r['wrong'])==sum(int(v['wrong']) for v in s) and float(r['peak_loss_N'])==max(float(v['maxloss_N']) for v in s)
        ok('3840 full fields by training variant and step count',valid)
        y=[q for q in rows('pressure_link/stations') if q['kind']=='combined' and q['mode']=='all']
        valid=len(y)==4
        for r in y:
            a=stat[r['arm']]
            valid=valid and len(a)==11520 and int(r['Jactive'])==117447
            valid=valid and all(int(r[k])==sum(v[k]=='1' for v in a) for k in ('before','delta','after','rel')) and all(
                int(r[k])==sum(int(v[k]) for v in a) for k in ('Jactive','Jweak','Jpass','Jabs','Jfail','Jopen'))
            valid=valid and all(float(r['max_'+k])==max(float(v[k]) for v in a) for k in ('after_high_m','delta_high_m','rel_high','Jrel_high'))
        ok('11520 changed-load and bar states by coefficient group',valid)
        ok('Sensor and derivative classifications resolved',unambiguous)
    if mode=='full':
        h=list(rows('summary/history'))
        ok('History development transfer rows',len(h)==3 and all(z['inputs']=='648' and z['separate_history']=='6' and z['weak']=='5' for z in h) and
             abs(float(first('summary/history',arm='Adjoint')['z_pooled_norm'])-.3071494620151362)<1.e-12)
        for slug,total in [('21_',480),('22_',12750),('23_',11520),('24_',264),('25_',27360),('26_',216),('27_',20)]:
            paths=list((root/'结果索引').glob(slug+'*.csv'))
            ok('Case index '+slug,len(paths)==1 and sum(1 for _ in read(paths[0]))==total,total)
        v=info('cost_view/checks');a=list(rows('cost_view/cost_check'))
        ok('Cost plot scenario count',v['modes']==54 and v['records']==1500 and v['checks']==len(a)==972)
        ok('Cost plot quantiles',all(float(z['q25'])<=float(z['ratio'])<=float(z['q75']) and
                              0<=int(z['faster'])<=int(z['models']) for z in a))
        pieces={'cost_view/checks':'cost-comparison.html','joint_view/checks':'variable-response.html'}
        for src,ref in pieces.items():
            matches=[p for p in root.glob('*.html') if sha(p)==info(src)['sha']]
            ok('Digest of interactive '+ref,len(matches)==1)
    if out is not None:
        out=out.resolve();out.mkdir(parents=True,exist_ok=False)
        with (out/'validation.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(marks[0]));w.writeheader();w.writerows(marks)
    print(mode,len(marks),'checks passed')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path)
    ap.add_argument('--root',type=Path,default=here)
    ap.add_argument('--mode',choices=['quick','accuracy','timing','joint','joint_time','truss','jacobian','guard','sequence','contrast','pressure','load_transfer','full','auto','hash'],default='auto')
    ap.add_argument('--skip-hash',action='store_true')
    a=ap.parse_args();run(a.root,a.out,a.mode,a.skip_hash)

