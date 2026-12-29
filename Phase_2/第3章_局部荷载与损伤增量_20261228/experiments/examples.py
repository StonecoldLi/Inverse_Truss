"""Run the same public command as described in the user guide, with FE checks."""
from common import *
import subprocess
def run(out,src,quick=False):
    assert_fresh(out);jobs=[]
    def case(name,input,method='fe',steps=2,bar=(),mode='M',jac=False,refine=False,pure=False):
        f=src/(input+'.json');args=[str(f),'--out',str(out/name),'--method',method]
        if pure:args+=['--seed','11','--check']
        else:
            args+=['--verify']
            if bar:
                args+=['--mode',mode]
                for key in bar:args+=['--change',key]
            if refine:args+=['--refine']
            if jac:args+=['--jacobian']
            if method!='fe':args+=['--steps',str(steps)]
        file='solver/'+('forward.py' if pure else 'query.py')
        subprocess.run([sys.executable,'-B',str(ROOT/file),*args],check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
        info=jread(out/name/'summary.json')
        cmd='python '+file+' '+' '.join(args).replace(str(out),'demo').replace(str(src),'inputs/examples').replace('\\','/')
        jobs.append(dict(name=name,method=method,input=input,command=cmd,used=info.get('used',method),refinement=info.get('refined'),
                  fallback=info.get('fallback'),loads=info.get('loads',info.get('cases')),hits=info.get('total_hits',info.get('joint_hits')),
                  mean_E=info.get('mean_E'),misses=info.get('missed_control'),max_loss_N=info.get('max_regret_N')))
        print(name,method,jobs[-1]['used'],jobs[-1]['hits'],jobs[-1]['misses'],flush=True)
    case('grid','G49_30')
    case('loss','G26_30','band',1)
    case('loss_guard','G26_30','guard',1)
    case('loss_checked','G26_30','guard',4)
    case('small','G49_6',bar=['1743:0.0001'],jac=True,refine=True)
    case('weak','G108_2',bar=['29:0.25'],jac=True,refine=True)
    if not quick:
        case('grid_guard','G49_30','guard',4)
        case('grid_coarse','G49_30','band',1)
        case('pure_graph','G49_30','gnn',pure=True)
        case('loads','G53_16','band',1)
        case('loads_probe','G53_16','probe',1)
        case('loads_guard','G53_16','guard',4)
        case('web1742','G49_6',bar=['1742:0.0001'],jac=True,refine=True)
        case('gravity','G49_6',bar=['1743:0.0001'],jac=True,refine=True,mode='G')
        case('small_checked','G49_6','guard',4,bar=['1743:0.0001'],jac=True)
        case('small_graph','G49_6','band',4,bar=['1743:0.0001'],jac=True)
        case('combined','G53_6',bar=['829:0.1','1059:0.08','2391:0.06','3755:0.04'],mode='G',jac=True,refine=True)
        case('weak_double','G108_2',bar=['29:0.25'],jac=True)
        case('box','box05_1_primary')
        case('mst','mst625','band',2)
    table(out/'index.csv',jobs)
    provenance(out/'environment.json',[__file__,ENGINE/'query.py',ENGINE/'forward.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--inputs',type=Path,default=INPUT/'examples')
    cli.add_argument('--quick',action='store_true')
    a=cli.parse_args();run(a.out.resolve(),a.inputs.resolve(),a.quick)

