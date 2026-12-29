"""Isolated forward-only reproduction.

Examples:
  python reproduce.py --out ../work1
  python reproduce.py --out ../work2 --mode accuracy --report-python C:/other/python.exe
No global software settings are changed. APDL logs are checked, never launched here.
"""
from pathlib import Path
import os,argparse,sys,shutil,subprocess,json,hashlib,time,csv
P=Path(__file__).resolve().parent
def run(mode,out,doc,measure,paired=None):
    if not __debug__:raise RuntimeError('Do not use -O.')
    out=out.resolve()
    if out.exists():raise FileExistsError('Use a fresh destination: '+str(out))
    if any(d in out.parents for d in [P/k for k in ['inputs','solver','experiments','refine-logs','results']]):
        raise ValueError('Choose a folder outside input, code and result trees')
    out.mkdir(parents=True)
    r=out/'results';e=out/'experiments'
    for key in ('solver','experiments','refine-logs','inputs'):
        ignore=['.ansys','__pycache__','*.pyc','*.log','*.db','*.rst','*.err','*.emat','*.esav','*.DSP','*.mntr','*.stat','*.full','*.page']
        if key=='inputs' and mode in ('full','accuracy'):ignore+=['complex','examples']
        shutil.copytree(P/key,out/key,ignore=shutil.ignore_patterns(*ignore))
    for key in ['checks.py','recurrent.py','positions.py','local_modes.py','station_delta.py','verify_increment.py','joint.py','verify_joint.py','verify_outputs.py','checked_joint.py','catalog_load.py','known_pair.py','local_fit.py','verify.py']:
        if (P/key).exists():shutil.copy2(P/key,out/key)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    def go(module,loc,*options,python=None):
        src=(out if module in ('checks','recurrent','positions','local_modes','station_delta','verify_increment','joint','verify_joint','verify_outputs','known_pair','local_fit','verify') else e)/(module+'.py')
        args=[str(python or sys.executable),'-B',str(src)]+[str(q) for q in options]+['--out',str(loc)]
        note=loc.relative_to(out).as_posix().replace('/','_')
        if loc==out/'结果索引':note+='_'+module
        if loc==r/'summary':
            note+='_'+module
            if '--mode' in options:note+='_'+str(options[options.index('--mode')+1])
        print('Running',note,flush=True)
        t=time.time()
        with (out/(note+'.log')).open('wb') as fp:
            proc=subprocess.run(args,cwd=out,env=env,stdout=fp,stderr=subprocess.STDOUT)
        if proc.returncode:raise RuntimeError('See '+str(out/(note+'.log')))
        print('  OK',round(time.time()-t,1),'s',flush=True)
    def locations():
        go('local_modes',r/'local4',out/'inputs/examples/G49_6.json','--member','4','--drop','0.10','--verify')
        go('local_links',r/'local_mapdl','--raw',out/'inputs/local_mapdl')
        for name,params in [('sensor_small',['--change','1743:0.0001']),('sensor_mix',['--change','4:0.10','--change','6:0.08','--mode','G']),
                            ('sensor_fallback',['--change','1743:0.10','--tol-um','1e-10'])]:
            go('station_delta',r/name,out/'inputs/examples/G49_6.json','--request',r/'recurrent/request.json','--verify',*params)
        for key in ('small','mix','fallback'):
            go('verify_increment',r/('bound_'+key),out/'inputs/examples/G49_6.json','--run',r/('sensor_'+key),
                '--request',r/'recurrent/request.json')
        if (r/'examples/weak').exists():
            go('verify_increment',r/'bound_weak',out/'inputs/examples/G108_2.json','--run',r/'examples/weak')
        for kind in ('fe','band'):
            go('positions',r/('point_'+kind),out/'inputs/examples/G49_6.json','--method',kind,'--member','1743','--drop','0.10',
               '--request',r/'recurrent/request.json','--steps','2','--verify')
    def paired_examples():
        for code,method in [('joint_fe','fe'),('joint_band','band')]:
            go('joint',r/code,'--verify','--jacobian','--method',method,'--steps','2')
            go('verify_joint',r/('joint_check_'+method),'--model',out/'inputs/examples/G49_6.json','--run',r/code)
        go('joint_test',r/'joint_test')
        go('row_test',r/'row_test')
    if mode in ('quick','timing','joint','joint_time','truss','jacobian','guard','sequence','contrast'):
        for n in ['fit/filters.json','bounded/bounded.json']:
            (r/n).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(P/'results'/n,r/n)
    if mode=='quick':
        go('checks',r/'checks');go('examples',r/'examples','--quick')
        go('linkcheck',r/'mapdl','--raw',out/'inputs/mapdl')
        go('recurrent',r/'recurrent');locations();paired_examples()
    if mode in ('accuracy','full'):
        go('loads',out/'inputs/complex')
        go('cases',out/'inputs/examples')
        jobs=[('bridge','design'),('train','fit'),('choose','selection'),('spectrum','spectrum'),('main_load','load'),
              ('known','known'),('precision','precision'),('check108','check108'),('refined','refined'),
              ('gradient_accuracy','gradient'),('signals','signals'),('drift','drift'),('difference','difference'),
              ('enrichment','enrich'),('robust','robust'),('transfer','transfer'),('bounded_fit','bounded'),
              ('bounded_test','bounded_test'),('reliability','reliability'),('station_check','station')]
        for script,key in jobs:go(script,r/key)
        go('linkcheck',r/'mapdl','--raw',out/'inputs/mapdl')
        go('viewer',r/'viewer','--html',out/'single-member.html')
        go('checks',r/'checks');go('examples',r/'examples');go('recurrent',r/'recurrent')
        locations();go('station_stats',r/'summary')
        go('locality',r/'locality');go('local_limits',r/'local_limits');go('local_stats',r/'summary')
        go('measurement',r/'measurement');go('confirm',r/'confirm')
        go('measurement_stats',r/'summary',python=doc);go('confirm_stats',r/'summary',python=doc)
        go('enclose_test',r/'arithmetic_test')
        go('enclose_all',r/'arithmetic')
        go('enclose_stats',r/'summary')
        for k in ('loads','damage'):go('aggregate',r/'summary','--mode',k,python=doc)
        go('supplement',r/'summary','--mode','accuracy',python=doc)
    if mode in ('joint','full'):
        paired_examples()
        go('joint_cases',r/'joint_cases')
        go('joint_cases',r/'columns_cases','--all-columns')
        go('row_audit',r/'row_audit')
        go('joint_view',r/'joint_view','--html',out/'variable-response.html')
        go('joint_stats',r/'summary','--mode','accuracy')
    if mode in ('truss','full'):
        if mode=='full':
            go('small_truss',out/'inputs/examples')
        go('truss_change',r/'truss_change')
        for steps in ('1','2','4'):
            model=out/'inputs/examples/G106_2.json'
            go('joint',r/('triangle'+steps),'--model',model,'--request',out/'inputs/examples/G106_request.json',
               '--method','band','--steps',steps,'--verify','--jacobian')
            go('verify_outputs',r/('triangle_check'+steps),'--model',model,'--run',r/('triangle'+steps))
    if mode in ('jacobian','full'):
        if mode=='jacobian':
            use=(paired.resolve() if paired else P)/'results'
            for key in ('joint_cases/scores','columns_cases/delta','columns_cases/scores'):
                shutil.copytree(use/key,r/key)
        if mode=='full':shutil.copy2(P/'inputs/examples/G49_request.json',out/'inputs/examples/G49_request.json')
        go('transfer_test',r/'transfer_test')
        go('transfer_audit',r/'transfer_audit')
        go('joint',r/'joint_html','--method','band','--steps','2','--verify','--jacobian','--request',out/'inputs/examples/G49_request.json')
        go('verify_outputs',r/'output_html','--model',out/'inputs/examples/G49_6.json','--run',r/'joint_html')
    if mode in ('guard','full'):
        go('route_test',r/'route_test')
    if mode in ('contrast','full'):
        if mode=='full':shutil.copy2(P/'inputs/examples/G106_pair.json',out/'inputs/examples/G106_pair.json')
        go('pair_test',r/'pair_test')
        go('known_pair',r/'contrast_position','--bounded','--a','1743:0.1','--b','1742:0.1')
        go('known_pair',r/'contrast_degree','--bounded','--a','1743:0.1','--b','1743:0.1001')
        go('known_pair',r/'contrast_triangle','--model',out/'inputs/examples/G106_2.json','--request',
            out/'inputs/examples/G106_pair.json','--a','7:0.1','--b','7:0.1001','--bounded')
        go('pair_contrast',r/'pair_contrast')
    if mode in ('pressure','full'):
        go('pressure_fit',r/'pressure_matrices','--stage','moments')
        go('pressure_fit',r/'pressure_fit','--stage','fit')
        go('pressure_test',r/'pressure_test')
        note=['--skip-cross'] if mode=='pressure' and not (P/'results/bounded_test/scores.csv').exists() else (
         ['--archive',P/'results/bounded_test'] if mode=='pressure' else [])
        go('pressure_stats',r/'pressure_stats',*note)
        go('pressure_index',out/'结果索引')
    if mode in ('load_transfer','full'):
        if mode=='load_transfer':
            (r/'pressure_fit').mkdir(parents=True,exist_ok=True)
            shutil.copy2(P/'results/pressure_fit/coefficients.json',r/'pressure_fit/coefficients.json')
        for nm,mdl,arm,n in [('replaced','G49_16','mix_avg_convex','1'),('combined','G53_16','mix_bar_direct','2'),('original','G26_30','old_avg_convex','1')]:
            go('local_fit',r/('local_'+nm),out/('inputs/examples/'+mdl+'.json'),'--arm',arm,'--steps',n,'--verify')
        comp=(P/'results' if mode=='load_transfer' else r)/'transfer_audit'
        note=['--compare',comp] if (comp/'models/G25.csv').is_file() else ['--skip-check']
        go('pressure_transfer',r/'pressure_transfer',*note)
        go('pressure_transfer_stats',r/'pressure_link')
        go('load_index',out/'结果索引')
    if mode in ('timing','full'):
        for k in ('moving','state','field'):go('timing',r/('time_'+k),k,'--reps',measure)
        for name,k in [('catalog','catalog'),('reciprocal_catalog','dual'),('end_to_end','e2e'),('selected_bench','selected')]:
            go(name,r/('time_'+k),'--reps',measure)
        go('selected_stats',r/'summary',python=doc)
        go('aggregate',r/'summary','--mode','timing',python=doc)
        go('supplement',r/'summary','--mode','timing',python=doc)
        for what in ('dual','selected','block'):go('recurrent',r/('recurrent_'+what),'--catalog',what)
    if mode in ('joint_time','full'):
        if mode=='joint_time':shutil.copytree(P/'results/columns_cases/delta',r/'columns_cases/delta')
        go('joint_time',r/'time_joint','--reps',measure)
        go('columns_time',r/'time_columns','--reps',measure)
        go('joint_stats',r/'summary','--mode','timing')
    if mode in ('sequence','full'):
        go('menu_test',r/'menu_test')
        go('sequence',r/'sequence','--reps',measure)
        go('sequence_stats',r/'sequence')
    if mode=='full':
        go('cost_view',r/'cost_view','--html',out/'cost-comparison.html')
        go('navigation',out/'结果索引')
        go('evidence',out/'结果索引')
        go('history_check',r/'summary')
        go('pair_index',out/'结果索引')
    print('Finished',mode,out)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--mode',choices=['quick','accuracy','timing','joint','joint_time','truss','jacobian','guard','sequence','contrast','pressure','load_transfer','full'],default='quick')
    cli.add_argument('--report-python',type=Path,help='Optional Python environment with pandas and numpy.')
    cli.add_argument('--rounds',type=int,default=7)
    cli.add_argument('--joint-root',type=Path,help='Optional joint replay root for mode jacobian.')
    a=cli.parse_args()
    if a.rounds<7:cli.error('At least 7 rounds are required for the published summaries')
    run(a.mode,a.out,a.report_python.resolve() if a.report_python else None,a.rounds,a.joint_root)

