"""05.2, no training. First run with --record, default compares without writing."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

assert __debug__
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
OUT = Path(__file__).resolve().parent
STAGE = OUT.parents[1]
ROOT = STAGE.parents[1]
sys.path[:0] = [str(ROOT),str(STAGE/'02'),str(STAGE/'04/condition'),
                str(ROOT/'stage_3/3D_SpatialStructures/phase2')]

import numpy as np
import scipy
import geometry52 as geo
import loads52 as loads
import checks52 as fe


def read(name):
    with (STAGE/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def table(rows):
    b = io.StringIO(newline='')
    writer = csv.DictWriter(b,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return b.getvalue().encode('utf-8-sig')


def preflight():
    old = OUT.parent
    for line in (OUT/'prior.sha256').read_text().splitlines():
        h,name = line.split(' ',1)
        payload = (old/name).read_bytes()
        if name=='RESULTS.md':
            payload = payload.split(b'\n## 05.2',1)[0]
        assert hashlib.sha256(payload).hexdigest().upper()==h,name
    for name,h in json.loads((old/'sources.json').read_bytes())['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    f = read('05/family_checks.csv')
    assert len(f)==len({(r['case'],r['state'],r['load']) for r in f})==36
    assert all(float(r['max_rel_check'])<=1e-10 and int(r['mechanisms'])==0 for r in f)


def actual(bars):
    return next(k for k,v in [('below_S1',149),('S1',500),('S2',1000),('S3',2000),
                              ('S4',3000),('S5',5000)] if bars<=v)


def run(record):
    preflight()
    plan = geo.roster(read)
    cells = Counter((p['family'],p['band'],p['pattern']) for p in plan)
    assert len(cells)==8 and set(cells.values())=={3}
    dev = geo.View('dev')
    history = list(geo.history(ROOT))
    history.append(('05.1_T3',np.array(json.loads((OUT.parent/'inputs.json').read_bytes())['T3']['base']['xyz_m'])))
    assert len(history)==165
    families,checks,invariance,pairs,loadrows,screen = [],[],[],[],[],[]
    files = {}
    for p in plan:
        grid = p['family']=='G1'
        if grid:
            control,primary,other = geo.grid(p,dev)
        else:
            control,primary,other = geo.box(p)
            screen.extend(geo.distinct(p['base'],primary['xyz_m'],history))
            history.append((p['base'],primary['xyz_m']))
        weight = loads.weight(control)
        ec = loads.attach(control,weight,False)
        ep = loads.attach(primary,weight,True)
        match = fe.common(control,primary)
        iso = geo.isomorphic(primary,control['connectivity'])
        brace_iso = geo.isomorphic(primary,other) if grid else iso
        assert not iso and not brace_iso,('merge equivalent variants before counting',p)
        count = len(match[1])
        assert count==(8*p['m']*p['n'] if grid else 13*p['n']+5-4*(p['n']//2))
        for side,x,err in [('control',control,ec),('primary',primary,ep)]:
            name = p['base']+'_'+side
            main = side=='primary'
            bracing = p['pattern'] if main else ('G0' if grid else geo.PATTERNS[1-geo.PATTERNS.index(p['pattern'])])
            info,stats = loads.info(name,x,err)
            loadrows.extend(info)
            stability,rows,inv = fe.check(name,x)
            checks.extend(rows)
            invariance.extend(inv)
            bars = len(x['member_ids'])
            assert bars==((8+int(main))*p['m']*p['n'] if grid else 13*p['n']+5)
            if grid and not main:
                assert actual(bars)==p['band']
            sx,sy,sz = x['mask'].sum(0)
            families.append(dict(case=name,**p,side=side,connection=bracing,mapdl=int(main and p['pick']),
                actual_band=actual(bars),fixed_X=sx,fixed_Y=sy,fixed_Z=sz,Lref_m=x['Lref_m'],
                common_bars=count,exclusive_bars=bars-count,pair_iso=int(iso),brace_iso=int(brace_iso),
                own_weight_N=-loads.weight(x).sum(),**stats,**stability))
            out = io.BytesIO()
            np.savez_compressed(out,**x)
            files['arrays/'+name+'.npz'] = out.getvalue()
        pairs.extend(fe.changes(p,control,primary,match))
        print('checked',p['base'],flush=True)
    assert len(families)==len({r['case'] for r in families})==48
    assert sum(r['mapdl'] for r in families)==8
    expected = {(r['case'],key) for r in families for key in ('VABHDW' if r['side']=='primary' else 'VABHD')}
    for rows in (checks,invariance,loadrows):
        assert len(rows)==len(expected)==264 and {(r['case'],r['key']) for r in rows}==expected
    assert len(pairs)==len({(r['base'],r['key']) for r in pairs})==144
    assert len(screen)==12*165+66
    for name,rows in [('families',families),('family_checks',checks),('pairs',pairs),('loads',loadrows),
                      ('invariance',invariance),('geometry_screen',screen)]:
        files[name+'.csv'] = table(rows)
    files['environment.json'] = json.dumps(dict(python=sys.version,numpy=np.__version__,
                    scipy=scipy.__version__,networkx=geo.nx.__version__),indent=2).encode()
    for name,data in files.items():
        path = OUT/name
        if path.exists():
            assert path.read_bytes()==data,('archive mismatch',name)
        else:
            assert record, ('missing',name)
    for name,data in files.items():
        path = OUT/name
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
    print('verified',len(families),len(checks),len(pairs),len(files))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    run(parser.parse_args().record)
