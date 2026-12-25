"""S3-02: retrospective cross-table checks, Python standard library, no raw cases or keys."""
import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
S3 = ROOT / "Phase_3/stage_3"
C = ROOT / "Phase_3/stage_2/S2-06/work/continuous"
R = C.parent / "refine"
S1 = S3 / "S3-01"
ACCESS = []


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def source(path, locator):
    raw = path.read_bytes()
    ACCESS.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                       bytes=len(raw), mode='read-only', role='retrospective_evaluation', locator=locator))
    return raw.decode('utf-8-sig')


def indexed(path, keys, expected):
    rows = csv.DictReader(io.StringIO(source(path, ','.join(keys))))
    idx = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        need(key not in idx, f'duplicate {path} {key}')
        row['_line'] = rows.line_num
        idx[key] = row
    need(len(idx) == expected, f'row count {path}')
    return idx


def render(rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,'.13g') if isinstance(v,float) else v for k,v in row.items()})
    return buf.getvalue().encode('utf-8-sig')


def emit(name, rows):
    path = HERE / name
    buf = render(rows)
    if sys.argv[1:] == ['--build'] and not path.exists():
        with path.open('xb') as dest:
            dest.write(buf)
    if name == 'sources.csv' and path.read_bytes() != buf:
        old = list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
        current = list(csv.DictReader(io.StringIO(buf.decode('utf-8-sig'))))
        need(len(old)==len(current),'source roster')
        for a,b in zip(old,current):
            if a != b:
                need(a['path']==b['path']=='Phase_3/stage_3/astra_phase3_stage3_todo_v1.0_20261225.md',
                     'source changed '+a['path'])
                print('NOTE project checklist registration changed. Check protocol separately.')
        return
    need(path.read_bytes() == buf, 'output differs '+name)


def close(a,b):
    need(abs(float(a)-float(b))<1e-12, f'mismatch {a} vs {b}')


COUNTS = ('h','n','fp','healthy_publish','pre','alarm','refuse','hit','unique','pub','missed',
          'wrong_first','wrong_list','failed')


def summarize(rows, reference=None):
    q = {k:sum(int(row[k]) for row in rows) for k in COUNTS}
    for r in rows:
        need(r['cut']==rows[0]['cut'], 'cut drifts across graphs')
        need(int(r['pub'])==int(r['unique'])+int(r['wrong_first'])==int(r['n'])-int(r['missed']), 'write count')
        close(r['fp_rate'],int(r['fp'])/int(r['h']))
        close(r['hit_rate'],int(r['hit'])/int(r['n']))
    q.update(cut=rows[0]['cut'], fp_rate=q['fp']/q['h'], hit_rate=q['hit']/q['n'])
    for k,weight in [('l1','n'),('mae','unique'),('loss','n')]:
        q[k] = math.fsum(float(r[k])*int(r[weight]) for r in rows if int(r[weight]))/q[weight]
    if reference is not None:
        for k,v in q.items():
            close(v,reference[k])
    q['R1_rate'] = q['unique']/q['n']
    q['graph_R3'] = mean(int(r['hit'])/int(r['n']) for r in rows)
    q['graph_FP'] = mean(int(r['fp'])/int(r['h']) for r in rows)
    q['graph_L1'] = mean(float(r['l1']) for r in rows)
    # P and A are fully known in this archived calculation. No extra interceptors.
    q['AP11'] = q['hit']
    q['AP10'] = q['alarm']-q['hit']
    q['AP01'] = q['pre']-q['hit']
    q['AP00'] = q['n']-q['pre']-q['AP10']
    need(min(q[k] for k in ('AP11','AP10','AP01','AP00'))>=0,'AP counts')
    return q


def run():
    for p,where in [
        (HERE.parent/'plan.md','接口小样与历史分栏'),
        (S3/'astra_phase3_stage3_todo_v1.0_20261225.md','L149–194'),
        (S1/'key/decision.md','L108–136'),(S1/'work/protocol.md','L9–11,34–37,45,56'),
        (C/'README.md','L3–15'), (C/'grade.py','L9–11,22–38,47–73'),
        (C/'simulate.py','L37–67'), (C/'predictor.py','L9–23,31–51'),
        (R/'README.md','L7–15'), (R/'grade.py','L1,17–18,32–34,90–95')]:
        source(p,where)
    registry = indexed(S1/'work/split.csv',('g',),30)
    totals = indexed(C/'overall.csv',('design','mode'),12)
    exclude = indexed(C/'excluded_two.csv',('design','mode'),12)
    pairs = indexed(C/'paired.csv',('design','mode','base','event'),16)
    graphs = indexed(C/'by_graph.csv',('design','mode','g'),360)
    group = dict(all30=list(range(25,55)), excl28=[g for g in range(25,55) if g not in (35,45)],
                 exposed2=[35,45], cylinder10=list(range(25,35)))
    for g in group['all30']:
        r = registry[str(g),]
        need(r['role']=='dev' and int(r['design'])==(g in group['exposed2']) and
             int(r['cylinder10'])==(g in group['cylinder10']), 'register')
    bygraph, aggregate = [], []
    for design in ('z_55','xyz_35'):
        for truth in ('cont','disc'):
            a,b='A_'+truth,'B_'+truth
            for g in group['all30']:
                p,q = [graphs[design,k,str(g)] for k in (a,b)]
                need(p['h']==q['h'] and p['n']==q['n'], 'paired denominator')
                close(p['loss'],q['loss'])
                row = dict(design=design,truth=truth,g=g,family=registry[str(g),]['family'],
                           design_exposed=int(g in group['exposed2']),A_line=p['_line'],B_line=q['_line'],
                           h=int(p['h']),n=int(p['n']))
                for method,z in [('A',p),('B',q)]:
                    for field in ('cut','fp','pre','alarm','hit','unique','pub','wrong_first','mae','l1','failed'):
                        row[method+'_'+field] = z[field]
                row['delta_hit'] = int(q['hit'])-int(p['hit'])
                row['delta_R3'] = row['delta_hit']/row['n']
                row['delta_FP'] = (int(q['fp'])-int(p['fp']))/row['h']
                bygraph.append(row)
            for scope,ids in group.items():
                ref_table = {'all30':totals,'excl28':exclude}.get(scope)
                stats = []
                for mode in (a,b):
                    ref = ref_table[design,mode] if ref_table else None
                    stats.append(summarize([graphs[design,mode,str(g)] for g in ids],ref))
                x,y = stats
                whole=scope=='all30'
                row=dict(origin='S2-06/continuous',calibration='mixed30',design=design,truth=truth,scope=scope,
                         n_graph=len(ids),h=x['h'],n=x['n'])
                for m,q in zip((a,b),stats):
                    prefix=m[0]+'_'
                    row.update({prefix+k:v for k,v in q.items() if k not in ('h','n')})
                    row[prefix+'overall_line'] = totals[design,m]['_line'] if whole else ''
                    for field in ('fp_lo','fp_hi','hit_lo','hit_hi'):
                        row[prefix+field] = totals[design,m][field] if whole else ''
                    need(totals[design,m[0]+'_cont']['cut']==q['cut']==totals[design,m[0]+'_disc']['cut'],
                         'cut by truth type')
                if whole:
                    need(x['n']==x['h']==60000,'full batch')
                for event,count,rate,graph in [('hit','hit','hit_rate','graph_R3'),('alarm0','fp','fp_rate','graph_FP')]:
                    p = pairs[design,b,a,event]
                    if whole:
                        add,drop=int(p['add']),int(p['drop'])
                        need(add-drop==y[count]-x[count],event+' gain-loss')
                        need(0<=x[count]-drop==y[count]-add and x[count]+add<=x['n' if event=='hit' else 'h'],
                             'intersection')
                        close(p['avg30'],y[graph]-x[graph])
                    row[event+'_net']=y[count]-x[count]
                    row[event+'_rate_delta']=y[rate]-x[rate]
                    row[event+'_graph_delta']=y[graph]-x[graph]
                    for field in ('add','drop','lo30','hi30','_line'):
                        row[event+'_'+field.strip('_')]=p[field] if whole else ''
                    row[event+'_both_yes']=x[count]-drop if whole else ''
                    row[event+'_both_no']=x['n' if event=='hit' else 'h']-x[count]-add if whole else ''
                aggregate.append(row)
    need(len(bygraph)==120 and len(aggregate)==16,'coverage')
    emit('historical.csv',aggregate)
    emit('graph_pairs.csv',bygraph)
    emit('sources.csv',ACCESS)
    print('History OK: 16 rows, 120 graph pairs, 8 paired-event net checks,',len(ACCESS),'open sources.')


if __name__=='__main__':
    run()
