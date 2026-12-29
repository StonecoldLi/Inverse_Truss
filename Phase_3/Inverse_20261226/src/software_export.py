"""Post-study extra: package only historical G35 mapping, input and verification channels."""
from base import *
import shutil
p=P/'stage_1/T02-A/ansys'
w=OUT/'software_cases/ansys_G35'
path=w/'observed';q=w/'evaluation_only'
for v in [path,q]:v.mkdir(parents=True,exist_ok=False)
known=readj(OUT/'handoff/ansys_receipt.json')['raw']
idx=[]
def copy(f,d):
    key=sha(f)
    if f.parent==p/'job':assert key==known[f.name]
    shutil.copyfile(f,d/f.name)
    assert sha(d/f.name)==key
    idx.append(dict(source=f.relative_to(P).as_posix(),path=(d/f.name).relative_to(w).as_posix(),sha256=key))
for n in ['xyz01','elem00']+[f'u{i:02d}' for i in range(1,15)]:copy(p/f'job/{n}.txt',path)
for i in range(1,15):copy(p/f'job/bar{i:02d}.txt',q)
for n in ['steps.csv','increments.csv','rounding.csv']:copy(p/n,q)
tab(w/'source_files.csv',idx)
print('copied G35',len(idx))

