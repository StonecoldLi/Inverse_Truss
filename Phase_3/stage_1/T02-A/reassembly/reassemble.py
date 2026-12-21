"""Independent 6x6 truss element assembly and paired C06/W+X checks for T02-A."""
import os, sys, io, csv, json, hashlib, time, platform, argparse, re
from pathlib import Path
from datetime import datetime
from collections import Counter

def now():
    return datetime.now().astimezone().isoformat(timespec='microseconds')

started = now()
tick = time.perf_counter
start = tick()
for key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MKL_DYNAMIC'] = 'FALSE'
os.environ['OMP_DYNAMIC'] = 'FALSE'
import numpy as np
import scipy
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
import psutil, threadpoolctl

D = Path(__file__).resolve().parent
A = D.parent
ROOT = A.parents[2]
TAG = 'dev_C2_S1_01'
LD = ('C06', 'W+X')
RATES = (.10, .25)
NOMINAL = ROOT / 'Phase_2/stage_2/05/nominal/dev_C2_S1_01.npz'
PIN = 'bc169eccb0970527ca28501efda3fce62f2ef9a9a53a9e434afc1b78ad71d672'
LAYOUT, SELECTION, REF = A/'layout.csv', A/'selection.csv', A/'verification/reference.npz'
ALLOWED = {D/'reassemble.py', D/'protocol.md', NOMINAL, LAYOUT, SELECTION, REF}
OUTNAMES = {'direct.npz', 'results.csv', 'totals.csv', 'failures.csv', 'summary.json', 'timing.csv', 'access.csv'}
access, failures, times, totals, deltas = [], [], [], [], []
sha = lambda b: hashlib.sha256(b).hexdigest()
norm = lambda x: float(np.linalg.norm(x))
run = dict(started=started, python=sys.version, executable=sys.executable, os=platform.platform(),
           cpu=platform.processor(), packages={p.__name__:p.__version__ for p in (np, scipy, psutil, threadpoolctl)},
           logical_cpus=psutil.cpu_count(), argv=sys.argv, pid=os.getpid(), seed=None,
           method='FP64 6x6 block accumulation / zero prescribed displacements / COLAMD SuperLU / 2 RHS',
           source_hashes={}, output_hashes={}, layouts=[72], tag=TAG, loads=LD, rates=RATES)
def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def audit(event, args):
    if event!='open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if not path.is_relative_to(ROOT):
        return
    writing = bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok = ((path.parent==OUT and path.name in OUTNAMES) if writing else path in ALLOWED)
    access.append(dict(timestamp=now(), path=path.relative_to(ROOT).as_posix(), mode=str(args[1]), allowed=int(ok)))
    if not ok:
        raise PermissionError(path)

def read(path):
    require(path.resolve(strict=True)==path and path in ALLOWED, str(path))
    b = path.read_bytes()
    run['source_hashes'][path.relative_to(ROOT).as_posix()] = sha(b)
    return b

def emit(name, b):
    require(name in OUTNAMES, name)
    with (OUT/name).open('xb') as fp:
        fp.write(b)
    run['output_hashes'][name] = sha(b)

def table(name, rows, fields=None):
    f = io.StringIO(newline='')
    w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    emit(name, f.getvalue().encode('utf-8-sig'))

def rows(path):
    source = read(path)
    require(sha(source)=={
        LAYOUT:'ecda5eb9938a2e3c57c7847509fcdbbb31f77947a85aef4bb21b3154aa925266',
        SELECTION:'3807b6d9742b87a21899e30cda9c64ed46dd4cdfe6074d2cc0621ef85081fc63'
    }[path], 'frozen selection or layout')
    return list(csv.DictReader(io.StringIO(source.decode('utf-8-sig'))))

def threads():
    pools = threadpoolctl.threadpool_info()
    require(pools and all(q['num_threads']==1 for q in pools), 'native thread count')
    return pools

def validate():
    read(D/'protocol.md')
    read(D/'reassemble.py')
    b = read(NOMINAL)
    require(sha(b)==PIN, 'nominal archive digest')
    fields = 'tag units xyz_m connectivity node_ids member_ids member_role E_Pa area_m2 length_m fixed free H__direct_combo__C06_F H__basis__W+X_F'.split()
    with np.load(io.BytesIO(b),allow_pickle=False) as f:
        x = {k:f[k] for k in fields}
    require(str(x['tag'])==TAG and str(x['units'])=='m,N,kg,Pa', 'tag or units')
    for v in x.values():
        if v.dtype.kind=='f':
            require(v.dtype==np.float64 and np.isfinite(v).all(), 'invalid SI values')
    ij = x['connectivity']
    free, fixed = x['free'], x['fixed']
    require(ij.shape==(336,2) and ij.min()>=0 and ij.max()<98, 'rods')
    require(len(set(x['node_ids']))==98 and len(set(x['member_ids']))==336, 'duplicate IDs')
    require(len(free)==260 and len(fixed)==34 and np.array_equal(np.sort(np.r_[free,fixed]), np.arange(294)), 'supports')
    require((x['area_m2']>0).all() and (x['E_Pa']>0).all() and (x['length_m']>0).all(), 'nonpositive')
    require(Counter(x['member_role'])==Counter(upper_chord=97, lower_chord=71, web=168), 'role counts')
    design, chosen = rows(LAYOUT), rows(SELECTION)
    z = np.array([int(r['dof']) for r in design])
    require(len(z)==72 and set(z)==set(free[free%3==2]),'free vertical DOFs')
    require([int(r['rank']) for r in design] in (list(range(1,73)),list(range(72))), 'rank')
    for r,i in zip(design,z):
        require(str(x['node_ids'][i//3])==r['node'] and free[int(r['free_row'])]==i,'sensors')
    ids = list(x['member_ids'])
    selected = [ids.index(r['member']) for r in chosen]
    require(len(chosen)==len(set(selected))==9, 'nine unique rods')
    roles = [str(x['member_role'][j]) for j in selected]
    require(Counter(roles)==Counter(upper_chord=3, lower_chord=3, web=3), 'selected classes')
    for j,row,role in zip(selected,chosen,roles):
        require(role==row['role'], 'selection role '+str(ids[j]))
    forces = np.array([x['H__direct_combo__C06_F'].ravel(),x['H__basis__W+X_F'].ravel()]).T
    require(forces.shape==(294,2), 'nodal loads')
    return x, forces, z, chosen, selected

def assemble_solve(x, loads, j, d):
    # Both geometry and stiffness start from nominal fields for every state.
    t = tick()
    free, fixed, xyz = x['free'], x['fixed'], x['xyz_m']
    full = np.zeros((294,294), np.float64)
    rigidity = np.empty(336)
    directions = np.empty((336,3))
    for e,(a,b) in enumerate(x['connectivity']):
        dr = xyz[b]-xyz[a]
        L = float(np.sqrt(dr[0]**2+dr[1]**2+dr[2]**2))
        require(abs(L-x['length_m'][e])<1.e-12, 'element length')
        n = dr/L
        directions[e] = n
        E = x['E_Pa'][e]*(1.-d if e==j else 1.)
        rigidity[e] = E * x['area_m2'][e] / L
        Q = rigidity[e]*np.outer(n,n)
        block = np.block([[Q,-Q],[-Q,Q]])
        indices = [3*a,3*a+1,3*a+2,3*b,3*b+1,3*b+2]
        full[np.ix_(indices,indices)] += block
    require(np.array_equal(full, full.T),'asymmetric')
    reduced = csc_matrix(full[np.ix_(free,free)])
    t1 = tick()
    factor = splu(reduced, permc_spec='COLAMD')
    t2 = tick()
    U = np.zeros((294,2))
    U[free] = factor.solve(loads[free])
    t3 = tick()
    # Tension positive. Assemble reactions from end forces, not K times U.
    displacements = U.reshape(98,3,2)
    balance = -loads.copy().reshape(98,3,2)
    axial = np.empty((336,2))
    for e,(a,b) in enumerate(x['connectivity']):
        extension = directions[e] @ (displacements[b]-displacements[a])
        axial[e] = rigidity[e]*extension
        pair = np.outer(directions[e], axial[e])
        balance[a] -= pair
        balance[b] += pair
    balance = balance.reshape(294,2)
    ratios = [norm(balance[free,i])/norm(loads[free,i]) for i in range(2)]
    t4 = tick()
    times.append(dict(member=('H' if j is None else str(x['member_ids'][j])), rate=d,
                      assembly_ms=1000*(t1-t), factor_ms=1000*(t2-t1), solve_2rhs_ms=1000*(t3-t2),
                      recovery_ms=1000*(t4-t3), total_ms=1000*(t4-t), nnz=reduced.nnz,
                      equilibrium_C06=ratios[0], equilibrium_WX=ratios[1]))
    return U.T.copy(), axial.T.copy(), balance[fixed].T.copy()

def independent(x, loads, chosen, selected, z):
    old = assemble_solve(x, loads, None, 0.)
    sols = [[assemble_solve(x, loads, j, d) for d in RATES] for j in selected]
    out = dict(members=np.array([r['member'] for r in chosen]), rates=np.array(RATES), loads=np.array(LD),
               free=x['free'], fixed=x['fixed'], z=z, node_ids=x['node_ids'], member_ids=x['member_ids'])
    for k,q in enumerate('UNR'):
        out[q+'0'] = old[k]
        out[q] = np.stack([[v[k] for v in row] for row in sols])
    stream = io.BytesIO()
    np.savez_compressed(stream,**out)
    emit('direct.npz',stream.getvalue())
    run['independent_saved'] = now()
    return out

def record(kind, case, direct, primary, eq=None):
    row = dict(case)
    tests = []
    def check(test, value, limit):
        ok = np.isfinite(value) and value<=limit
        tests.append(ok)
        if not ok:
            failures.append(dict(group=kind, key=case['key'], test=test, observed=value, limit=limit))
    if eq is not None:
        row['equilibrium_rel'] = eq
        check('equilibrium', eq, 1.e-9)
    for key in ('u','uz','N','R'):
        ref, alt = direct[key], primary[key]
        val, other = norm(ref), norm(alt)
        abserr = norm(ref-alt)
        floor = 1.e-11 if key in ('u','uz') else 1.e-5
        limit, other_limit = 1.e-6*val+floor, 1.e-6*other+floor
        strict = min(limit,other_limit)
        row.update({key+'_ind_norm':val,key+'_primary_norm':other,key+'_abs_err':abserr,
                    key+'_ind_limit':limit,key+'_primary_limit':other_limit,key+'_ratio':abserr/strict,
                    key+'_pass':int(abserr<=strict)})
        check(key,abserr,strict)
    row['passed'] = int(all(tests))
    return row

def compare(x, chosen, z, out):
    run['comparison_start'] = now()
    with np.load(io.BytesIO(read(REF)),allow_pickle=False) as f:
        ref = {k:f[k] for k in ('members','loads','rates','U','U0','N','N0','R','R0')}
    for k in ('members','loads','rates'):
        require(np.array_equal(ref[k],out[k]), 'reference key mismatch '+k)
    for q in ('U','N','R','U0','N0','R0'):
        require(ref[q].shape==out[q].shape and ref[q].dtype==np.float64 and np.isfinite(ref[q]).all(), q)
    for state in (out,ref):
        for q in ('U','U0'):
            require((state[q][...,x['fixed']]==0).all(), 'support DOF '+q)
    def fields(data, load, sample=None):
        def get(q):
            return data[q+'0'][load] if sample is None else data[q][sample+(load,)]
        u = get('U')
        return dict(u=u[x['free']], uz=u[z], N=get('N'), R=get('R'))
    def eq(i,load):
        return times[i]['equilibrium_C06' if load==0 else 'equilibrium_WX']
    for ell,load in enumerate(LD):
        base = fields(out,ell)
        parent = fields(ref,ell)
        row = dict(key=TAG+'/H/'+load,tag=TAG,member='',role='',kind='H',rate=0.,load=load)
        totals.append(record('total',row,base,parent,eq(0,ell)))
        for i,r in enumerate(chosen):
            for k,d in enumerate(RATES):
                row = dict(key=TAG+'/M/'+r['member']+'/'+str(d)+'/'+load,tag=TAG,member=r['member'],
                           role=r['role'],kind=r['kind'],rate=d,load=load)
                a = fields(out,ell,(i,k))
                b = fields(ref,ell,(i,k))
                totals.append(record('total',row,a,b,eq(1+2*i+k,ell)))
                deltas.append(record('delta',row,{q:a[q]-base[q] for q in a},{q:b[q]-parent[q] for q in b}))
    require(len(totals)==len(set(r['key'] for r in totals))==38,'total keys')
    require(len(deltas)==len(set(r['key'] for r in deltas))==36,'delta keys')
    require(len(times)==19,'timing keys')
    table('totals.csv',totals)
    table('results.csv',deltas)
    for name,records in [('healthy',[r for r in totals if r['kind']=='H']),('total',totals),('delta',deltas)]:
        summary = {'n':len(records),'passed':sum(r['passed'] for r in records)}
        for q in ('u','uz','N','R'):
            worst = max(records,key=lambda r:r[q+'_ratio'])
            summary[q] = dict(max_abs_err=max(r[q+'_abs_err'] for r in records),
                              max_ratio=worst[q+'_ratio'], worst_key=worst['key'],
                              passed=sum(r[q+'_pass'] for r in records))
        run[name] = summary
    run['max_equilibrium_rel'] = max(r['equilibrium_rel'] for r in totals)

def main():
    run['threads_before'] = threads()
    t = tick()
    x, forces, z, chosen, selected = validate()
    require({(r['role'],r['kind']) for r in chosen}==
            {(a,b) for a in ('upper_chord','lower_chord','web') for b in ('strong','weak','near')}, 'selection coverage')
    run['input_ms']=1000*(tick()-t)
    t = tick()
    data = independent(x, forces, chosen, selected, z)
    run['direct_incl_export_ms']=1000*(tick()-t)
    table('timing.csv',times)
    t = tick()
    compare(x,chosen,z,data)
    run['comparison_incl_export_ms']=1000*(tick()-t)
    run['threads_after'] = threads()
    run['factorizations'] = len(times)
    run['rhs'] = 2*len(times)
    run['assembly_solve_recover_ms'] = sum(v['total_ms'] for v in times)
    run['median_ms'],run['p95_ms'] = np.percentile([v['total_ms'] for v in times],[50,95]).tolist()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', help='New output folder under reassembly, letters and digits only')
    args=cli.parse_args()
    OUT=D
    if args.replay:
        require(re.fullmatch('[A-Za-z0-9_]+',args.replay), 'invalid replay name')
        OUT=D/args.replay
        OUT.mkdir(exist_ok=False)
    require(not any((OUT/k).exists() for k in OUTNAMES),'Use --replay with a new folder name to preserve evidence')
    np.ones((8,8)) @ np.ones((8,8))
    sys.addaudithook(audit)
    try:
        main()
    except Exception as exc:
        failures.append(dict(group='run',key=TAG,test='exception',observed=repr(exc),limit=''))
        raise
    finally:
        table('failures.csv',failures,'group key test observed limit'.split())
        run['failures']=len(failures)
        run['ended']=now()
        run['script_s']=tick()-start
        run['peak_wset_bytes']=getattr(psutil.Process().memory_info(),'peak_wset',None)
        run['read_scope']='Python audit events within the project after imports. Last two writes listed separately.'
        run['log_writes']=['access.csv','summary.json']
        table('access.csv',access,'timestamp path mode allowed'.split())
        emit('summary.json',json.dumps(run,ensure_ascii=False,indent=2).encode('utf-8'))
        print(json.dumps({k:run.get(k) for k in ('delta','healthy','failures','script_s','max_equilibrium_rel')},indent=2))
    if failures:
        sys.exit(1)
