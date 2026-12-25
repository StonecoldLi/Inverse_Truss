"""Read-only audit of exported records. Index interval exceptions and concise pair tables."""
import sys,hashlib,io,csv,json,math
from pathlib import Path
from collections import Counter
W=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
inputs={}; outputs={}
def load(name):
    p=W/name
    b=p.read_bytes()
    inputs[name]=hashlib.sha256(b).hexdigest()
    return b
def read(name):return csv.DictReader(io.StringIO(load(name+'.csv').decode('utf-8')))
def write(name,b):
    p=W/name
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    outputs[name]=hashlib.sha256(b).hexdigest()
def save(name,records):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    write(name+'.csv',b.getvalue().encode())
def main():
    load('annex.py')
    assert json.loads(load('validation.json'))['passed']
    curves=list(read('paired_overview'))
    totals={r['cfg']:r for r in read('overview')}
    mapping={(r['g'],r['cfg']):r['ref'] for r in read('cost') if r['status']=='ok'}
    info=[]; counts=Counter(); distinct=set(); rows=0; bounds=Counter()
    for r,v in zip(read('scored'),read('submitted')):
        rows+=1
        assert all(r[k]==v[k] for k in ['cfg','j','g','alarm','refusal'])
        assert r['failed']==r['refusal']==r['over_budget']=='0'
        assert int(r['published'])==int(r['interval_valid'])+int(r['empty_ci'])
        if int(r['empty_ci']):
            assert v['interval']=='[]' and float(v['estimate']) in (.8,math.nextafter(.8,0.))
            bounds[v['estimate']]+=1
            assert v['ref']==mapping[v['g'],v['cfg']]
            counts[r['scope']]+=1
            distinct.add((v['g'],v['ref'],v['j']))
            info.append({**{k:r[k] for k in ('cfg','g','case','j','scope','d','unique_hit','l1','covered')},
                        **{k:v[k] for k in ('ref','first','estimate','interval','input_sha')}})
    assert len(info)==105 and rows==68400
    save('empty_intervals',info)
    out=[]
    for r in curves:
        if r['metric']!='top_hit' or r['scope']!='primary':continue
        x,y=totals[r['A']],totals[r['B']]
        assert int(x['top'])-int(y['top'])==int(r['added'])-int(r['lost'])
        out.append(dict(contrast=r['contrast'],A=r['A'],B=r['B'],parents=r['parents'],n=r['n'],
                        A_top=x['top'],B_top=y['top'],added=r['added'],lost=r['lost'],
                        delta_pp=round(float(r['A_minus_B'])*100,5),lo_pp=round(float(r['lo'])*100,5),
                        hi_pp=round(float(r['hi'])*100,5),A_pre=x['pre'],B_pre=y['pre'],
                        A_healthy_fp=x['healthy_fp'],B_healthy_fp=y['healthy_fp'],A_L1=x['L1'],B_L1=y['L1']))
    assert len(out)==134
    save('primary_pairs',out)
    extra=dict(version='S2-03/1.0.0',published_empty=dict(counts),distinct_model_case_empty=len(distinct),
               at_upper_bound_within_one_ulp=dict(bounds),inputs=inputs,outputs=dict(outputs),
               initial_check=dict(script='55d9caf44ac04c706bf849a1dd44e15a436d93e27f0094b1bdbe7325203ce2e4',
                   inputs=['annex.py','validation.json','paired_overview.csv','overview.csv','cost.csv','scored.csv','submitted.csv'],
                   outputs=[],exception='exact float equality to 0.8 failed; accept one adjacent representable value in this diagnostic only'))
    write('annex.json',(json.dumps(extra,indent=2)+'\n').encode())
    print(counts,len(distinct))
main()
