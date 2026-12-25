"""Read-only by default. --seal creates a single local manifest for the first delivery."""
import re,sys,math
from collections import Counter
from versions import W,KEY,TODO,PACK,sha,parse,check,audit,emit,json
FILES="""README.md plan.md versions.py replay11.py cost.py verify.py access.csv sources.csv
run.json registrations.csv paired_keys.csv denominators.csv contrasts.csv overlap.csv
list_examples.csv defer_by_graph.csv failures.csv""".split()
def table(n):return list(parse((W/(n+'.csv')).read_bytes()))
def test():
    old,aliases=audit()
    check(emit(aliases)==(W/'registrations.csv').read_bytes(),'checklist provenance')
    allowed={W/n for n in FILES+['delivery.sha256']}|{KEY,TODO}
    for base in PACK:
        allowed.update(base/n for n in old[base])
    for n in ('README.md','plan.md'):
        for link in re.findall(r'\]\(([^)]+)\)',(W/n).read_text(encoding='utf8')):
            check((W/link.split('#')[0]).resolve() in allowed,link)
    rec=json.loads((W/'run.json').read_bytes())
    check(rec['threads_before']==rec['threads_after']==1 and rec['threads_unchanged'],'threads')
    check(rec['elapsed']<900 and rec['peak_bytes']<4*2**30,'resources')
    for n,pin in rec['outputs'].items():
        check(n in FILES and sha((W/n).read_bytes())==pin,n)
    for n,count in [('access',117),('sources',117),('registrations',39),('paired_keys',1608),
                    ('overlap',34),('list_examples',11),('defer_by_graph',62),('denominators',2),
                    ('contrasts',4),('failures',6)]:
        rows=table(n)
        check(len(rows)==count and all(None not in row and None not in row.values() for row in rows),n)
    events=table('access')
    for event,src in zip(events,table('sources')):
        event.pop('at')
        check(event==src and src['result']!='reject','provenance')
    keys=table('paired_keys')
    check(len({x['file_row0'] for x in keys})==len(keys),'pair uniqueness')
    c=Counter()
    for x in keys:
        z=x['z_q4']=='C' and x['z_q0_5']=='R'
        b=x['xyz_q4']=='C' and x['xyz_q0_5']=='R'
        cat='both' if z and b else 'z_only' if z else 'xyz_only' if b else None
        check(x['lost_correct']==cat,'pair status')
        c[cat]+=1
    check(c==Counter(both=142,z_only=733,xyz_only=733),'intersections')
    for x in table('denominators'):
        v=[y for y in table('defer_by_graph') if y['design']==x['design'] and y['g']!='all']
        check(len(v)==30 and sum(int(y['lost']) for y in v)==875,'graph set')
        for y in v:
            for kind in ('H','D'):
                check(sum(j*int(y[kind+'_len'+str(j)]) for j in (1,2,3))==int(y[kind+'_rods']),'review burden')
        def total(a,b=None):return math.fsum(int(y[a])/(int(y[b]) if b else 1) for y in v)
        for field,value in [('pooled',total('lost')/total('D_defer')),
                ('conditional_after_graph_sampling',total('lost','nD')/total('D_defer','nD')),
                ('mean_of_graph_conditionals',total('lost','D_defer')/30)]:
            check(abs(float(x[field])-value)<1.e-13,field)
    print('PASS K3-03 versions, 1608 distinct paired keys, three denominators, review list lengths and local links')
if __name__=='__main__':
    check(sys.argv[1:] in ([],['--seal']),'arguments')
    raw=''.join(sha((W/n).read_bytes())+'  '+n+'\n' for n in sorted(FILES)).encode()
    path=W/'delivery.sha256'
    if len(sys.argv)==1:check(path.read_bytes()==raw,'delivery mismatch')
    test()
    if sys.argv[1:]==['--seal']:
        with path.open('xb') as out:out.write(raw)
    check(path.read_bytes()==raw,'manifest')
    print('PASS',len(FILES),'files',sha(raw))
