"""Check cross-file denominators and local references before indexing this supplement."""
from pathlib import Path
import sys,csv,io,hashlib,re,os,json
from bs4 import BeautifulSoup
D=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert Path.cwd()==D and sys.argv[1:] in (['create'],['verify'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with (D/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(f):return json.loads((D/f).read_bytes())
assert sha(D.parent/'T03-A/manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
for log in ('solve_115646_827855','compare_120336_630719','diagnostic_120751_315753'):
    r=obj('logs/'+log+'.json')
    assert r['ok'] and r['blocked']==0 and len(rows('logs/'+log+'.csv'))==r['events']
    if log.startswith('diagnostic'):
        assert r['code']==sha(D/'sensitivity.py') and r['direct']==sha(D/'compare.py')
        assert r['summary']==obj('diagnostics/summary.json')
    else:
        assert r['source']==sha(D/'run.py') and r['protocol']==sha(D/'protocol.md')
        if log.startswith('solve'):assert r['result']['receipt']==sha(D/'ansys/receipt.json')
        else:assert r['compare']==sha(D/'compare.py') and r['result']==obj('results/summary.json')
metrics=rows('results/metrics.csv');bad=rows('results/exceedances.csv')
assert len(metrics)==10 and len(bad)==12
assert [int(t['step']) for t in bad]==[3,4,5,6,9,10,11,12,15,16,17,18]
assert all(t['kind']=='increment' and t['field']=='N_raw_N' for t in bad)
assert all(r['passed']==r['n'] or r['field']=='N_raw_N' and r['kind']=='increment' and r['passed']=='0' for r in metrics)
obs=rows('results/observations.csv')
assert len(obs)==84 and all(t['within_displacement_limit']=='1' for t in obs)
states=rows('results/same_member.csv');paired=rows('diagnostics/paired.csv')
assert len(states)==12 and len(paired)==360 and len(rows('diagnostics/bias.csv'))==450
for x in states:
    p,=[q for q in paired if q['g']==x['g'] and q[x['noise']+'_row']==x['row']]
    assert (p['member'],p['d'])==(x['member'],x['d'])
    assert abs(float(p['D0_'+x['noise']])-float(x['D0_python']))<1.e-5
assert [(t['lost'],t['error_gte_signal']) for t in rows('diagnostics/by_step.csv')]==[('205','339'),('112','229'),('31','94')]
assert len(rows('source_register.csv'))==0
page=BeautifulSoup((D/'evidence.html').read_text(encoding='utf-8'),'html.parser')
assert len(page.select('article'))==4 and len(page.select('table tr'))==7 and not page.select('script')
assert [len(t.select('input')) for t in page.select('.tabs')]==[3,2,3]
for group in page.select('.tabs'):
    assert len(group.select('[checked]'))==1
    for t in group.select('input'):
        label=t.find_next_sibling()
        assert label.name=='label' and label.get('for')==t['id'] and 'panel' in label.find_next_sibling()['class']
assert all((D/t['href']).is_file() for t in page.select('a'))
index=D/'manifest.csv'
links=0
for md in ('README.md','protocol.md','transfer_plan.md','independent/review.md'):
    p=D/md
    for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
        if link.startswith('https://'):continue
        q=p.parent/link.split('#')[0]
        assert q==index or q.exists(),(p,link)
        links+=1
out=io.StringIO(newline='')
w=csv.writer(out);w.writerow(['file','bytes','sha256'])
n=0
for parent,dirs,files in os.walk(D):
    dirs[:]=sorted(k for k in dirs if Path(parent)/k!=D/'ansys/job/.ansys')
    for name in sorted(files):
        p=Path(parent)/name
        if p==index:continue
        assert p.resolve()==p
        w.writerow([p.relative_to(D).as_posix(),p.stat().st_size,sha(p)]);n+=1
data=out.getvalue().encode('utf-8-sig')
if sys.argv[1]=='create':
    with index.open('xb') as f:f.write(data)
else:assert data==index.read_bytes(),'delivery inventory changed'
print(sys.argv[1],n,'files',links,'local MD links, 8 panels, 12 native failures accounted for',sha(index))
