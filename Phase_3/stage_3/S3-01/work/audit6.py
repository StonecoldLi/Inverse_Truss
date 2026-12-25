"""S3-01 v1.0. 只在评价侧重计 S2-06 已发布开发批次。项目根运行 python -B .../audit6.py。
读取明确列出的公开提交、评分表及说明。无推断、抽样或历史程序调用。
"""
import argparse, csv, io, json, hashlib, zipfile, sys
from pathlib import Path
from decimal import Decimal
from xml.etree import ElementTree
from collections import defaultdict

import numpy as np
import scipy
from scipy.special import betaincinv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--write',action='store_true',help='仅补写缺失的附件，既有文件不覆盖。默认重算核对字节。')
args = parser.parse_args()
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
P = ROOT / 'Phase_3'
S = P / 'stage_2/S2-06'
W = S / 'work'
Q = P / 'chapter4_20261225'
DOC = P / '第4章_稀疏观测下空间网架杆件损伤识别与模型修正_初稿_20261225.docx'
log, failures, gaps = [], [], []
result = dict(version="S3-01/1.0", environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
              role="既有开放开发证据的事后评价。零训练、零新增样本、无随机流。文件清单见 sources6.csv。",
              failures=failures, missing_or_blocked=gaps, batches={}, paired=[], table_4_20=[], counterexamples={})
# Versions and case selectors explicitly follow the 2026-12-25 public batch READMEs.
docs = [
    (OUT/'plan.md', '登记方案 1.0'),
    (S/'key/补充决定_20261225.md','K2-06 L5–11'),
    (W/'README.md','L9–19 开放批次索引'),
    (S/'review/continuous/review.md','L5–7 前序核验范围'),
    (Q/'收尾复核与第四章结构.md','L3,17–18,25,31–33'),
    (Q/'text/06c.txt','L6–17 transfer 段'),
    (Q/'text/06d2.txt','L8–15 H4 段'),
    (Q/'text/06e.txt','L1 节号定位'),
    (W/'restoration/README.md','L3–18 H4 变差容差与逐图口径'),
    (W/'family/README.md','L5–9 分族预算'),
]
batches = [('refine',8,200000,120000,114480,48), ('transfer',16,60000,0,None,64), ('continuous',12,60000,60000,57600,48)]
for name, *_ in batches:
    docs += [(W/name/'plan.md','历史设计全段'),(W/name/'README.md','样本口径及开放归档行键')]
def read(path, key):
    file = path.relative_to(ROOT).as_posix()
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        log.append([file, '', '', key, '缺件'])
        raise
    log.append([file, len(data), hashlib.sha256(data).hexdigest(), key, '只读'])
    return data
def check(cond, context):
    if not cond:
        failures.append(context)
def table(path, fields):
    data = read(path, ','.join(fields)).decode('utf-8-sig').splitlines()
    rows = {}
    for lineno, row in enumerate(csv.DictReader(data), 2):
        key = tuple(row[k] for k in fields)
        if key in rows:
            raise ValueError(f'{path.name} L{lineno} 重键 {key}')
        row['line'] = lineno
        rows[key] = row
    return rows
def arrays(path, key, fields):
    with np.load(io.BytesIO(read(path,key)),allow_pickle=False) as archive:
        return tuple(archive[f] for f in fields.split())
def cp(x,n,t):
    return [0. if x == 0 else float(betaincinv(x,n-x+1,t)),
            1. if x == n else float(betaincinv(x+1,n-x,1-t))]
def close(a,b):
    # 14 significant digits in historical CSV, plus binary64 conversion / beta inversion.
    return abs(a-float(b)) <= 5e-14*max(abs(a),1e-12)+4e-15
def ntrue(x):
    return int(np.count_nonzero(x))
def keyed(label, action):
    try:
        action()
    except (FileNotFoundError, KeyError, IndexError, ValueError, OSError, zipfile.BadZipFile) as exc:
        gaps.append([label, type(exc).__name__, str(exc).replace(str(ROOT),'.')])
for path, marker in docs:
    keyed(marker, lambda: read(path,marker).decode('utf-8-sig'))
for name,count,n,ncal,k,tails in batches:
    folder = W/name
    is_ref = name == 'refine'
    fields = ['cfg'] if is_ref else ['design','mode']
    B = result['batches'][name] = dict(healthy=n,damage=n,own_calibration=ncal,rank_one_based=k,
            tail=f'0.05/{tails}',rows={},raw_replay='待核',max_CP_abs_error=0.)
    table_cache={name:None}
    def grouped():
        overall = table(folder/'overall.csv',fields)
        graphs = table(folder/'by_graph.csv',fields+['g'])
        table_cache[name]=graphs
        if len(overall)!=count or len(graphs)!=30*count:
            raise ValueError('总表或逐图行数不符')
        for key,r in overall.items():
            label = '/'.join(key)
            loc = name+'/'+label
            gr = [graphs[key+(str(g),)] for g in range(25,55)]
            totals = {f:sum(int(g[f]) for g in gr) for f in 'h n fp pre alarm hit unique pub'.split()}
            for f,v in totals.items():
                check(v==(n if f=='h' and is_ref else int(r[f])),[loc,f,'逐图与总表',v,r.get(f)])
            check(totals['n']==totals['h']==n,[loc,'分母'])
            fp,hit,alarm,pre = (totals[f] for f in ('fp','hit','alarm','pre'))
            cross = [[hit,alarm-hit],[pre-hit,n-alarm-pre+hit]]
            check(min(sum(cross,[]))>=0 and totals['unique']<=hit,[loc,'交叉计数或唯一首选不合法'])
            a,b = cp(fp,n,.05/tails),cp(hit,n,.05/tails)
            for f,val in zip(('fp_lo','fp_hi','hit_lo','hit_hi'),a+b):
                B['max_CP_abs_error']=max(B['max_CP_abs_error'],abs(val-float(r[f])))
                check(close(val,r[f]),[loc,f,val,r[f]])
            ok = [int(g['g']) for g in gr if int(g['fp'])*20<=int(g['h']) and int(g['hit'])*5>=int(g['n'])*4]
            data = B['rows'][label] = dict(overall_line=r['line'],by_graph_lines=[gr[0]['line'],gr[-1]['line']],
                    cut=float(r['cut']),totals=totals,cross_alarm_by_pre_yes_first=cross,
                    no_alarm=n-alarm,fp_CP=a,R3_CP=b,R3_point=hit/n,alpha_point=fp/n,
                    joint=('有区间支持' if a[1]<=.05 and b[0]>=.8 else ('仅点值达到' if fp*20<=n and hit*5>=n*4 else '未达到')),
                    graphs_both_points=ok,cylinders_both_count=sum(g<=34 for g in ok),L1=float(r['l1']),
                    archived_failure_count=int(r['failed']) if 'failed' in r else None)
            if is_ref:
                data['archive_bound_only']={f:float(r[f]) for f in ['cap','mc_cap','hit_hi']}
                data['cost']={f:int(r[f]) for f in ('n_station','raw_scalars')}
                for f,gcol in [('n_station','stations'),('raw_scalars','scalars')]:
                    check(int(r[f])==sum(int(g[gcol]) for g in gr),[loc,f,'逐图成本'])
            else:
                check(int(r['missed'])==n-alarm and int(r['refuse'])==0 and
                      int(r['failed'])==sum(int(g['failed']) for g in gr),[loc,'分解前提或失败数'])
    keyed(name+'/groups',grouped)
    def replay():
        # Frozen submissions are read before evaluation keys. No predictors or generation code.
        if is_ref:
            configs,score,ids,point=arrays(folder/'submission.npz','row0 × cfg，评分用','configs score ids point')
            labels = list(configs)
            g,truth,d,stage=arrays(folder/'design_and_keys.npz','评分专用 row0，stage 0/1/2','graph member0 loss stage')
            thresholds,stored_alarm=arrays(folder/'thresholds.npz','原定阈值与报警 row0 × cfg','thresholds alarms')
            check(np.array_equal(stage,np.repeat([0,1,2],[ncal,n,n])),[name,'stage 顺序'])
        else:
            ds,ms,score,ids,point=arrays(folder/'submission.npz','row0 × design × mode，评分用','designs modes score ids point')
            labels=[f'{de}/{m}' for de in ds for m in ms]
            g,truth,d,cont=arrays(folder/'keys.npz',f'评分专用 row0，定阈 {ncal}、健康及损伤各 {n}','gs truth d continuous')
            score,ids,point=score.reshape(-1,count),ids.reshape(-1,count,3),point.reshape(-1,count)
        if set(labels)!=set(B['rows']) or len(labels)!=count or score.shape!=(ncal+2*n,count):
            raise ValueError('配置/提交缺键')
        if not all(a.shape==(len(score),) for a in (g,truth,d)) or set(g)!=set(range(25,55)) or not ((truth[:-n]<0).all() and (truth[-n:]>=0).all()):
            raise ValueError('评分键不合规')
        def loss_for(label):
            if is_ref: return d[-n:]
            m=label.split('/')[-1]
            if m=='beyond': return np.full(n,.35)
            return (cont if m in {'continuous','A_cont','B_cont','B_proj','B_loadproj'} else d)[-n:]
        def group_count(values,graphs):
            return np.bincount(graphs[values],minlength=55)[25:]
        events={}
        graphs=table_cache[name]
        if graphs is None: raise ValueError('逐图记录缺失')
        for j,label in enumerate(labels):
            item=B['rows'][label]
            loc=name+'/'+label
            s=score[:,j]
            if not np.isfinite(s).all() or not np.isfinite(point[:,j]).all():
                gaps.append([loc,'非有限值，停止本行肯定性判断'])
                continue
            cut=np.partition(s[:ncal],k-1)[k-1] if ncal else result['batches']['refine']['rows'][label.split('/')[0]]['cut_full']
            check(close(cut,item['cut']),[loc,'阈值',float(cut),item['cut']])
            item['cut_full']=float(cut)
            if is_ref:
                check(thresholds[j]==cut and np.array_equal(stored_alarm[:,j],s>cut),[loc,'阈值或报警位'])
            fp=s[ncal:ncal+n]>cut
            alarm=s[-n:]>cut
            nom=ids[-n:,j]
            correct=nom==truth[-n:,None]
            pre=correct.any(axis=1)
            size=(nom>=0).sum(axis=1)
            check(not np.any((np.diff(np.sort(nom,axis=1),axis=1)==0)&(np.sort(nom,axis=1)[:,1:]>=0)),[loc,'名单重复'])
            hit=alarm & pre & (size>0) & (size<=3)
            pub=alarm & (point[-n:,j]>0) & (nom[:,0]>=0)
            first=pub & correct[:,0]
            cross=[[ntrue(aa & pp) for pp in (pre,~pre)] for aa in (alarm,~alarm)]
            check(cross==item['cross_alarm_by_pre_yes_first'],[loc,'交叉表',cross])
            chosen=point[-n:,j]*pub
            loss=loss_for(label)
            l1=float(np.mean(np.where(first,abs(chosen-loss),loss+chosen)))
            check(close(l1,item['L1']),[loc,'全杆L1',l1,item['L1']])
            raw=dict(healthy_equal=ntrue(s[ncal:ncal+n]==cut),damage_equal=ntrue(s[-n:]==cut),
                     pre_empty=ntrue(size==0),damage_alarm_no_publish=ntrue(alarm&~pub),L1=l1)
            if ncal: raw['calibration_equal']=ntrue(s[:ncal]==cut)
            item['raw']=raw
            for field,event in [('fp',fp),('alarm',alarm),('pre',pre),('hit',hit),('unique',first),('pub',pub),
                                ('h',np.ones(n,bool)),('n',np.ones(n,bool))]:
                gg=g[ncal:ncal+n] if field in ('fp','h') else g[-n:]
                counts=group_count(event,gg)
                check(ntrue(event)==item['totals'][field],[loc,field,ntrue(event),item['totals'][field]])
                reference=[int(graphs[tuple(label.split('/'))+(str(i),)][field]) for i in range(25,55)]
                check(np.array_equal(counts,reference),[loc,field,'逐图计数差异'])
            if name=='continuous':
                events[label]={'hit':hit,'alarm0':fp}
        B['raw_replay']='按原始 row0、配置、逐图核算。见 failures 与 missing_or_blocked'
        if name=='continuous':
            pairs=table(folder/'paired.csv',['design','mode','base','event'])
            for (de,mode,base,ev),r in pairs.items():
                new,old=events[de+'/'+mode][ev],events[de+'/'+base][ev]
                add,drop=ntrue(new&~old),ntrue(old&~new)
                check((add,drop)==(int(r['add']),int(r['drop'])),[name,'paired',r['line'],add,drop])
                result['paired'].append(dict(line=r['line'],design=de,base=base,mode=mode,event=ev,add=add,drop=drop,net=add-drop))
    keyed(name+'/replay',replay)

def table20():
    text=read(Q/'text/06d.txt','L12–20 表 4-20，L23 投影区间').decode('utf-8-sig').splitlines()
    with zipfile.ZipFile(io.BytesIO(read(DOC,'word/document.xml 第 20 表，6 × 6 数值'))) as z:
        xml=ElementTree.fromstring(z.read('word/document.xml'))
    rows=xml.findall('.//{*}tbl')[19].findall('{*}tr')
    if len(rows)!=7: raise ValueError('表 4-20 行数变化')
    for i,mode in enumerate(('A_cont','B_cont','A_disc','B_disc','B_proj','B_loadproj'),1):
        cells=[''.join(t.text or '' for t in c.findall('.//{*}t')) for c in rows[i].findall('{*}tc')]
        src=text[i+12].split('|')[1:]
        check(cells==src,['4-20',i,'文稿与表源差异'])
        vals=[]
        for design in ('z_55','xyz_35'):
            r=result['batches']['continuous']['rows'][design+'/'+mode]
            vals += [Decimal(r['totals'][f])*100/60000 for f in ['fp','hit']]+[Decimal(str(r['L1']))]
        for j,(shown,num) in enumerate(zip(cells[2:],vals)):
            check(abs(Decimal(shown)-num) <= Decimal('0.00005' if j%3==2 else '0.005'),['4-20',i,j,shown,str(num)])
        check(len(cells)==8,['4-20',i,'列数'])
        result['table_4_20'].append(dict(source_line=i+13,mode=mode,word_cells=cells))
def counter():
    DG=table(W/'restoration/diagnostic.csv',['design','mode','group'])
    BG=table(W/'restoration/by_graph.csv',['design','mode','g'])
    AG=table(W/'restoration/structure_avg.csv',['design','mode','bucket'])
    for design in ('z_55','xyz_35'):
        for mode in ('A_cont','B_cont','A_disc','B_disc'):
            label=design+'/'+mode
            r=AG[design,mode,'all']
            ds=[BG[design,mode,str(i)] for i in range(25,55)]
            summary=dict(line=r['line'])
            for f in ('H4','r','health_H4'):
                avg=float(np.mean([(float(g['flex_error'])/float(g['flex_sum']))**.5 if f=='r' else float(g[f]) for g in ds]))
                check(close(avg,r[f]),[label,f,avg,r[f]])
                summary[f]=avg
            if mode=='B_cont':
                for group,f in [('ok','unique'),('wrong','wrong_first'),('miss','missed'),('healthy_err','fp')]:
                    dg=DG[design,mode,group]
                    item=result['batches']['continuous']['rows'][label]
                    totals=item['totals']
                    count=totals['pub']-totals['unique'] if f=='wrong_first' else item['no_alarm'] if f=='missed' else totals[f]
                    check(int(dg['n'])==count==sum(int(dg[c]) for c in ('gain','tie','worse')),[label,group,'H4 分母'])
                    summary[group]={f:int(dg[f]) for f in ['line','n','gain','tie','worse']}
                for f in ['gain','tie','worse']:
                    check(sum(int(g[f]) for g in ds)==sum(summary[group][f] for group in ['ok','wrong','miss']),[label,f,'H4 合计'])
            result['counterexamples'][label]=summary
def cap():
    row=table(W/'family/upper.csv',['layout','family'])['xyz_all','C1']
    result['counterexamples']['C1_xyz_all_archive_bound_only']={f:row[f] for f in ['line','family','g','n','upper','layout']}
keyed('4-20',table20)
keyed('restoration',counter)
keyed('family',cap)
buffer=io.StringIO(newline='')
writer=csv.writer(buffer)
writer.writerow(['path','bytes','sha256','locator','access'])
writer.writerows(log)
files={
    'sources6.csv':buffer.getvalue().encode('utf-8-sig'),
    'audit6.json':(json.dumps(result,ensure_ascii=False,indent=2)+'\n').replace('\n','\r\n').encode('utf-8')
}
print('source_count=',len(log),'differences=',len(failures),'gaps=',len(gaps))
if failures or gaps:
    print(failures[:8], gaps)
    sys.exit(1)
missing=[]
for filename,content in files.items():
    target=OUT/filename
    if not target.exists():
        missing.append(filename)
    elif target.read_bytes()!=content:
        sys.exit(filename+' 字节不符，请核输入摘要与数值环境。保留原件。')
    else:
        print(filename,'byte identical',hashlib.sha256(content).hexdigest())
if missing and not args.write:
    sys.exit('缺附件 '+str(missing)+'，--write 可补写。')
for filename in missing:
    with (OUT/filename).open('xb') as dst:
        dst.write(files[filename])
    print('created',filename)
