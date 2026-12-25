"""Standalone, fabricated scoring fixture. Run first. No label or archive imports."""
from pathlib import Path
from hashlib import sha256
import json,sys

W=Path(__file__).resolve().parent
cases=[
 ('a',[5,4,2,1],'ok'),       # equal to the alarm threshold
 ('b',[5,5,4,1],'ok'),       # nonunique winner
 ('c',[4,4,4,4],'ok'),       # tie overflows list
 ('d',[7,6,3,3],'ok'),       # drop the crossing group only
 ('e',[8,6,5,1],'loc_R'),
 ('f',[8,5,4,1],'mech_R'),
 ('g',[8,7,5,1],'over_budget'),
 ('h',[],'failed'),
 ('i',[4,3,2,1],'ok'),
 ('j',[8,7,6,1],'ok'),
 ('k',[8,6,5,1],'ok'),
 ('l',[8,7,5,1],'ok'),
 ('m',[6,4,3,1],'ok'),       # equal to the update threshold
 ('n',[7,5,4,1],'loc_R'),
 ('o',[],'failed'),
 ('p',[3,3,2,2],'ok')]
def submit(k,w,status):
    levels=sorted(set(w),reverse=True)
    groups=[[i+1 for i,x in enumerate(w) if x==v] for v in levels]
    # Log is monotone. Compare positive sums to 11 and 13 directly.
    s=sum(sorted(w,reverse=True)[:3]) if w else None
    alarm=None if s is None else s>11
    pre=[]
    for g in groups:
        if len(g)+len(pre)>3: break
        pre+=g
    official=pre if alarm and status in ['ok','mech_R'] else []
    first=groups[0][0] if official and len(groups[0])==1 else None
    update=first if first and s>13 and status=='ok' else None
    return dict(token=k,weights=w,status=status,sum3=s,alarm=alarm,pre=pre,issued=official,
                first=first,write=update,d_hat=.15 if update else 0.)
rows=[submit(*x) for x in cases]
payload=(json.dumps(rows,ensure_ascii=False,indent=2)+'\n').encode()
receipt=(sha256(payload).hexdigest()+'  fixture_submission.json\n').encode()
for file,buf in [('fixture_submission.json',payload),('fixture.sha256',receipt)]:
    p=W/file
    if p.exists():
        if p.read_bytes()!=buf: raise ValueError('submission conflict')
    elif '--build' in sys.argv:
        with p.open('xb') as f: f.write(buf)
    else: raise FileNotFoundError(file)
print('frozen',len(rows),receipt.decode().strip())
