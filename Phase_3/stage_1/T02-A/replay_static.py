"""Rerun the static benchmark in a new scratch tree, without touching handed-off results."""
import tempfile,csv,json,sys,os,hashlib,datetime,subprocess
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
dest=Path(tempfile.mkdtemp(prefix="t02a_",dir=sys.argv[1] if len(sys.argv)>1 else None))
out=dest/"Phase_3/stage_1/T02-A"
out.mkdir(parents=True)
print(out,flush=True)
for k in ('logs','labels','visible','verification','figures'):(out/k).mkdir()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return list(csv.DictReader(p.read_text(encoding="utf-8-sig").splitlines()))
inputs={}
def copy(src,fp):
    fp.parent.mkdir(parents=True,exist_ok=True)
    b=src.read_bytes()
    with fp.open('xb') as f:f.write(b)
    inputs[src.relative_to(ROOT).as_posix()]=sha(b)
begin=datetime.datetime.now().astimezone().isoformat()
for k in ['nominal/manifest.json','nominal/dev_C2_S1_01.npz','physics/mirror.json']:
    p=Path('Phase_2/stage_2/05')/k
    copy(ROOT/p,dest/p)
copy(D/'verification/checklist_v1.4_before.txt',dest/'Phase_3/astra_phase3_stage1_todo_v1.0_20261221.md')
p=Path('Phase_3/stage_1/T01_Review_KR/v1.2/decision.md')
copy(ROOT/p,dest/p)
for k in ['plan.md','split.csv','run.py','mirror.py','mechanics.py','register.py','generate.py','infer.py','worker.py','grade.py','verify.py','plots.py']:
    copy(D/k,out/k)
logs=[]
for phase in ['mirror','register','generate','infer','grade','verify','plots']:
    proc=subprocess.run([sys.executable,'-B','run.py',phase],cwd=out,capture_output=True,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    logs.append(dict(phase=phase,status=proc.returncode,stdout=proc.stdout.decode('utf-8'),stderr=proc.stderr.decode('utf-8')))
    if proc.returncode:raise RuntimeError(logs[-1])
def same(test,where):
    if not test:raise ValueError(where)
files={}
for k in ('visible/model.json','visible/observations.json','labels/truth.csv','selection.csv','layout.csv','mirror.csv',
          'verification/reference.npz','verification/load_keys.csv','verification/budget_ties.csv',
          'verification/nearest_direct.csv','verification/third_load.csv','third_cross.csv','verification/checks.json'):
    files[k]=sha((D/k).read_bytes())
    same(files[k]==sha((out/k).read_bytes()),k)
def without_clock(r):return {k:v for k,v in r.items() if k!='elapsed_ms'}
a,b=[[without_clock(r) for r in read(folder/'cases.csv')] for folder in [D,out]]
same(len(a)==1009 and a==b,'case replay')
A,B=[np.load(f/'predictions.npz',allow_pickle=False) for f in (D,out)]
arrays=[k for k in A.files if k!='ms']
for k in arrays:same(np.array_equal(A[k],B[k]),k)
receipt=dict(start=begin,end=datetime.datetime.now().astimezone().isoformat(),inputs=inputs,commands=logs,
             same_files=files,case_count=len(a),same_prediction_arrays=arrays,excludes=['elapsed_ms','ms'])
(dest/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
print('passed',len(files),len(a),arrays,flush=True)
