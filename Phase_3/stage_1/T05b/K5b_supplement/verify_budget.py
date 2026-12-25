"""Independent arithmetic and eligibility checks for the post-KR comparison."""
from pathlib import Path
from decimal import Decimal as M
from collections import Counter,defaultdict
from itertools import combinations
import sys,os,csv,hashlib,json,math
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
S=Path(__file__).resolve().parent;B=S.parent;D=S/'data'
assert B.name=='T05b' and S.name=='K5b_supplement'
def guard(event,a):
    if event!='open' or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0]))).resolve()
    write=bool(a[2]&(os.O_CREAT|os.O_TRUNC|os.O_RDWR|os.O_WRONLY|os.O_APPEND))
    if write and p!=D/'quality.json':raise PermissionError(p)
    if not write and p.is_relative_to(B.parents[2]) and not (p.parent==D or p.is_relative_to(S/'logs') or p in {B/name for name in ['bounds.csv','candidates.csv','truth.csv']}):raise PermissionError(p)
sys.addaudithook(guard)
def rows(p):
    with p.open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def q(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sign(v):return 'BM' if v//6 and v%6 else 'B' if v%6 else 'M' if v//6 else 'H'
def ik(v):return (v['id'],int(v['member']))
bounds=defaultdict(list)
for r in rows(B/'bounds.csv'):bounds[int(r['member'])].append(r)
g={ik(r):M(r['G']) for r in rows(D/'G.csv')}
rank={ik(r):r for r in rows(D/'ranking.csv')}
nodes={r['id']:r for r in rows(B/'candidates.csv')if r['layout']=='72'and r['known']=='0'}
requests={r['id']:r for r in rows(D/'requests.csv')}
assert set(g)==set(rank) and len(g)==4032 and len(requests)==len(nodes)==1344
picks={};expected=set()
for i,v in nodes.items():
    rods=list(map(int,v['top'].split('|')))
    counts={}
    for j in rods:
        x=g[i,j];spans=[]
        for a,s in enumerate(bounds[j]):
            assert sign(a)==s['mech']
            if M(s['Glo'])-M(s['pad_G'])<=x<=M(s['Ghi'])+M(s['pad_G']):
                spans.append((a,M(s['Vlo'])-M(s['pad_V']),M(s['Vhi'])+M(s['pad_V'])))
        n=sum(sign(a)!=sign(b) and max(lo,low)>min(hi,high) for (a,lo,hi),(b,low,high) in combinations(spans,2))
        assert n==int(rank[i,j]['points'])
        assert rank[i,j]['G_support']=='|'.join(str(a)for a,_,_ in spans)
        counts[j]=n
    top=max(counts.values());win=[j for j,z in counts.items()if z==top and z>0]
    j=win[0]if len(win)==1 else 0
    picks[int(i)]=j;req=requests[i]
    assert j==int(req['pair'])
    assert M(v['scores'].split('|')[0])-M(v['scores'].split('|')[1])>M('1e-9')
    assert int(req['first'])==rods[0] and int(req['matched'])==(rods[0] if j else 0)
    expected.add((i,rods[0]))
    if j:expected.add((i,j))
vkeys={ik(v) for v in rows(D/'V.csv')}
assert vkeys==expected
sha=hashlib.sha256(''.join(str(i)+','+str(picks[i])+'\n'for i in sorted(picks)).encode()).hexdigest()
assert sha=='cb4f2963f5f424735747ea4e50eedca6d025d518ee487c9db9e5c7216b3dd3b9'
# Only after ranking is verified, join truth for an independent count.
truth={r['id']:r for r in rows(B/'truth.csv')}
totals=defaultdict(Counter);conf=defaultdict(Counter)
for r in rows(D/'submitted.csv'):
    i,m=r['id'],r['method'];t=truth[i]
    if m=='G_check':continue
    a=int(r['alarm']);h=t['mech']=='H'
    hit=bool(not h and a and r['locref']=='0' and t['member'] in r['top'].split('|'))
    assert a>=int(nodes[i]['alarm']) and int(r['reads'])==18+150*int(int(requests[i][m])!=0)
    totals[m].update(dict(healthy=h,targets=not h,false_alarm=h and a,damaged_alarm=not h and a,hit3=hit,hit1=hit and r['first']==t['member'],
        joint3=hit and t['mech']==r['pred'],mech_reject=r['pred']=='R',loc_reject=int(r['locref']),all_reads=288+int(r['reads'])))
    conf[m][t['mech'],r['pred']]+=1
for row in rows(D/'results.csv'):
    m=row['method']
    if m not in totals:continue
    for k,x in totals[m].items():assert int(row[k])==x
    counts=conf[m]
    macro=sum(2*counts[c,c]/sum(n*((a==c)+(b==c)) for (a,b),n in counts.items())for c in ['H','M','B','BM'])/4
    assert math.isclose(macro,float(row['macro_f1']),abs_tol=1e-12)
assert len(totals)==3
for v in rows(D/'paired.csv'):
    assert sum(int(v[k])for k in ('gained','lost','both0','both1'))==int(v['n'])
    assert int(v['gained'])-int(v['lost'])==int(v['net'])
for mode in ['project','select','issue','predict','evaluate']:
    folder=max((S/'logs').glob(mode+'_20*'))
    info=json.loads((folder/'session.json').read_bytes())
    assert info['ok'] and not info['blocked'] and set(info['threads'])=={1} and info['access']==q(folder/'access.csv')
    access=rows(folder/'access.csv')
    assert all(r['allowed']=='1' for r in access)
    names={Path(r['path']).name for r in access if r['action']=='r'}
    if mode!='evaluate':assert names.isdisjoint(['truth.csv','scored.csv','results.csv'])
    if mode=='select':assert names.isdisjoint(['V.csv','issued.csv','frames.npz','probes.csv','submitted.csv'])
    assert names.isdisjoint(['third.csv','third_profiles.npz','main_x.npz'])
report=dict(decimal_checked=len(g),chosen_sha=sha,V_unique_keys=len(vkeys),recounts=totals,stages_checked=5)
payload=(json.dumps(report,indent=2)+'\n').encode()
p=D/'quality.json'
if p.exists():assert p.read_bytes()==payload
else:
    with p.open('xb')as f:f.write(payload)
print('Rechecked',len(g),'candidate scores and',len(totals)*len(truth),'trial decisions')
