# -*- coding: utf-8 -*-
"""S2-03 1.1.0, M1-M4. Read the released 1.0.0 package and review only."""
import csv, datetime, itertools, hashlib, io, json, math, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
for k in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import psutil, threadpoolctl

assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
BASE=W.parent
OLD=BASE/'work'
REV=BASE/'review'
ROOT=BASE.parents[2]
G=range(25,55)
spec={OLD/'manifest.csv':'d2c3d76bb0715388df955ad66c30c23a0b0375b9ba37de49c1a09f10701880fe',
      REV/'review.md':'ae509af2e37382b05dea0f40611aa50b89759f0ce252d1fab44b2f5a48ba762c',
      REV/'empty_ci_audit.csv':'4dbf6d28db6732dabacc09efb725275840a95bbbbf0f517d5ac33d0bd3d8fdf6',
      W/'corrections.py':None, W/'plan.md':None}
outputs={}; inputs={}; opens=Counter()
names='old_cost.csv old_support_by_family.csv old_xyz_order.csv old_coverage.csv old_empty_check.csv old_timing.csv old_notes.md old_audit.json'.split()
target={W/n for n in names}
def rel(p):return p.relative_to(BASE).as_posix()
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    wr=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    if p not in target and (wr or p not in spec):raise PermissionError(p)
    opens[('write ' if wr else 'read ')+rel(p)]+=1
sys.addaudithook(guard)
def now():return datetime.datetime.now().astimezone().isoformat()
def thread_state():
    np.eye(2)@np.eye(2)
    p=threadpoolctl.threadpool_info()
    assert p and all(w['num_threads']==1 for w in p)
    return p
def start():
    return dict(version='S2-03/1.1.0',source_version='S2-03/1.0.0',start=now(),before=thread_state(),
                python=sys.version,numpy=np.__version__,psutil=psutil.__version__,threadpoolctl=threadpoolctl.__version__)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
    assert p.resolve()==p and p in spec
    b=p.read_bytes()
    h=sha(b)
    assert spec[p] is None or h==spec[p],p
    assert inputs.setdefault(rel(p),h)==h
    return b
def rows(p):
    return csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'),newline=''))
def export(name,b):
    p=W/name
    assert p in target and p.resolve()==p
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    outputs[rel(p)]=sha(b)
def table(name,rs):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rs[0]),lineterminator='\n')
    w.writeheader();w.writerows(rs)
    export(name,buf.getvalue().encode())
def inputs_ready():
    read(W/'corrections.py');read(W/'plan.md')
    review=read(REV/'review.md').decode('utf-8-sig')
    assert all('**M%d**'%i in review for i in range(1,5))
    hist={r['file']:r['sha256'] for r in rows(OLD/'manifest.csv')}
    permitted=('graphs.csv cost.csv layout.csv sessions.csv workers.csv batch.py predict.py worker.py '
               'probes.csv online.csv overview.csv scored.csv submitted.csv empty_intervals.csv grid.csv '
               'reproduction.md setup_models.py score.py').split()
    permitted.extend(f'artifacts/generate/g{i}/identity.npz' for i in G)
    for n in permitted:spec[OLD/n]=hist[n]
    assert 'XYZ 为原站顺序逐站展开' in read(OLD/'reproduction.md').decode('utf8')
    assert 'idx=np.sort(raw)' in read(OLD/'setup_models.py').decode('utf8')
    assert 'ci == []' in read(OLD/'score.py').decode('utf8')
def timing():
    assert "limit=6 if tag!='submit' else 3" in read(OLD/'batch.py').decode('utf8')
    src=read(OLD/'predict.py').decode('utf8')
    assert 'probes=[0,1,38,39]' in src and 'probes[::-1]' in src and "Popen(" in src
    assert 'time.perf_counter_ns()' in read(OLD/'worker.py').decode('utf8')
    jobs=[r for r in rows(OLD/'sessions.csv') if r['phase']=='submit']
    workers=list(rows(OLD/'workers.csv'))
    assert len(jobs)==len(workers)==30 and all(r['threads']=='1' for r in jobs+workers)
    overlaps=max(sum(j['start']<=k['start']<j['end'] for j in jobs)for k in jobs)
    assert overlaps==3
    samples=defaultdict(dict)
    for r in rows(OLD/'online.csv'):
        group=samples[int(r['g']),r['ref']]
        j=int(r['j'])
        assert j not in group
        group[j]=float(r['ms'])
    probes=list(rows(OLD/'probes.csv'))
    assert len(probes)==len(samples)==1165
    assert set(samples)=={(int(r['g']),r['ref'])for r in probes}
    assert all((r['order_tests'],r['equal'],r['blocked'])==('4','1','1') for r in probes)
    assert all(sorted(vals)==list(range(40)) for vals in samples.values())
    return {k:list(v.values()) for k,v in samples.items()},overlaps
def check_times(ms,r):
    m,p=np.percentile(ms,[50,95])
    assert abs(m-float(r['median_ms']))<1e-12 and abs(p-float(r['p95_ms']))<1e-12
    return float(m),float(p)
def physical_and_runtime():
    times,overlap=timing()
    graphs={int(r['g']):r for r in rows(OLD/'graphs.csv')}
    legal={}; tri={}
    for i in G:
        with np.load(io.BytesIO(read(OLD/f'artifacts/generate/g{i}/identity.npz')),allow_pickle=False)as fp:
            f=fp['free']
            ids=fp['node_ids']
        legal[i]=(f,ids)
        assert np.all(np.diff(f)>0)
        tri[i]=set(map(int,f[f%3==2]//3))
        assert len(tri[i])==int(graphs[i]['free_z'])==int(graphs[i]['tri_nodes'])
        legal_dof=set(f.tolist())
        assert all(3*j+k in legal_dof for j in tri[i] for k in [0,1,2])
    by=defaultdict(list)
    for r in rows(OLD/'layout.csv'):
        i=int(r['g']); n=int(r['node_index0']); s=int(r['slot0']); dof=int(r['dof0'])
        f,ids=legal[i]
        assert int(f[s])==dof==3*n+'XYZ'.index(r['axis']) and str(ids[n])==r['node_id']
        by[i,r['cfg']].append((int(r['input_rank']),int(r['selection_rank']),s,n,r['axis']))
    assert sum(map(len,by.values()))==216029
    family=defaultdict(Counter); costs=[]; sequence=[]; aggregates=defaultdict(list)
    cols='tri_stations tri_channels support_horizontal_stations support_horizontal_channels support_X support_Y'.split()
    for row in rows(OLD/'cost.csv'):
        i=int(row['g']); c=row['cfg']; data=by.get((i,c),[])
        fam=graphs[i]['family']
        res={**row,'family':fam,'scale':graphs[i]['scale']}
        if not data:
            assert c=='main100_z3' and row['status']=='unavailable'
            costs.append({**res,**{k:'' for k in cols}})
            continue
        assert row['status']=='ok' and int(row['components'])==len(data)
        assert [x[0]for x in data]==sorted(x[1]for x in data)==list(range(1,len(data)+1))
        supp=[x for x in data if x[3] not in tri[i]]
        axes=Counter(x[4]for x in supp)
        assert not axes['Z'] and (not supp or row['arm'] in ('pool','one','random'))
        assert len({x[3]for x in data})==int(row['stations'])
        ns=len({x[3]for x in supp})
        add=dict(zip(cols,[int(row['stations'])-ns,len(data)-len(supp),ns,len(supp),axes['X'],axes['Y']]))
        costs.append({**res,**add})
        for label in ('all',fam):
            family[c,label].update(dict(graphs=1,graphs_using_support=int(bool(supp)),stations=int(row['stations']),
                                       components=len(data),**add))
        t=times[i,row['ref']]
        assert len(t)==int(row['timed'])
        check_times(t,row)
        aggregates[c].extend(t)
        if row['arm']=='xyz':
            sites=by[i,c[:-3]+'site']
            selected=[x[3] for x in sorted(sites,key=lambda v:v[1])]
            order=[x[3] for x in data[::3]]
            assert [(x[3],x[4]) for x in sorted(data,key=lambda v:v[1])]==[(n,a) for n in selected for a in 'XYZ']
            assert [(x[3],x[4]) for x in data]==[(n,a) for n in sorted(selected) for a in 'XYZ']
            assert [x[2] for x in data]==sorted(x[2] for x in data)
            sequence.append(dict(g=i,cfg=c,stations=len(selected),moved_stations=sum(a!=b for a,b in zip(order,selected)),
                                 selection_node_index0='|'.join(map(str,selected)),input_node_index0='|'.join(map(str,order))))
    time_rows=[]
    for r in rows(OLD/'overview.csv'):
        c=r['cfg']
        assert len(aggregates[c])==1200
        med,p95=check_times(aggregates[c],r)
        time_rows.append(dict(cfg=c,graphs=30,samples=1200,max_concurrent_submit_jobs=overlap,
                              order_replays_per_unique_model=8,pooled_median_ms=med,pooled_p95_ms=p95))
    assert len(costs)==1740 and len(by)==1710 and len(sequence)==210 and len(time_rows)==57
    table('old_cost.csv',costs)
    table('old_support_by_family.csv',[dict(cfg=c,family=label,**tot)for (c,label),tot in sorted(family.items())])
    table('old_xyz_order.csv',sequence)
    table('old_timing.csv',time_rows)
    return family,sum(v['moved_stations']>0 for v in sequence)

def coverage():
    records={(r['g'],r['cfg'],r['j']):r for r in rows(OLD/'empty_intervals.csv')}
    rev={(r['g'],r['cfg'],r['case']):r for r in rows(REV/'empty_ci_audit.csv')}
    assert len(records)==len(rev)==105
    bygroup=defaultdict(Counter)
    audit=[]; counts=Counter(); empty_keys=set(); n=0
    for sc,sub in itertools.zip_longest(rows(OLD/'scored.csv'),rows(OLD/'submitted.csv')):
        assert all(sub[k]==sc[k] for k in ('g','cfg','j'))
        n+=1
        g,c,j=[sc[k]for k in ('g','cfg','j')]
        ci=json.loads(sub['interval'])
        published=int(bool(sub['first']))
        hit=int(sc['unique_hit'])
        cov=int(bool(hit and ci and ci[0]-1e-14<=float(sc['d'])<=ci[1]+1e-14))
        empty=int(ci==[])
        assert published==int(sc['published'])==int(ci is not None)
        assert cov==int(sc['covered']) and empty==int(sc['empty_ci']) and int(bool(ci))==int(sc['interval_valid'])
        groups=[(sc['scope'],'')]
        if sc['d']:groups.append(('grade',sc['d']))
        for group,d in groups:
            bygroup[c,group,d].update(dict(n=1,unique_hit=hit,published=published,empty_ci=empty,
                                           correct_ci_n=int(hit and bool(ci)),empty_correct=empty*hit,covered=cov))
        if not empty:continue
        r=records[g,c,j]; ref=rev[g,c,sc['case']]
        assert all(sc[k]==r[k]==ref[k] for k in ('g','scope','case','d','unique_hit','covered','l1'))
        assert sub['input_sha']==r['input_sha'] and sub['first']==r['first']==ref['first']
        assert float(sub['estimate'])==float(r['estimate'])==float(ref['estimate']) and not cov
        assert sub['ref']==r['ref'] and ref['overflow_empty']=='1'
        assert abs(float(sub['estimate'])-.8)<=math.ulp(.8)
        if hit:
            assert sc['scope']=='strong' and float(sc['d'])==.8 and float(sc['error'])<=math.ulp(.8)
        counts[sc['scope'],hit]+=1
        empty_keys.add((g,r['ref'],j,hit))
        mid,half,cap=[float(ref[k]) for k in ('mid','half','cap')]
        # The review records are rounded to six decimal places. Bound the entire
        # propagated range rather than matching reconstructed scores by rounding.
        eps=0.500001e-6
        lower=mid-half-cap-3*eps
        assert lower>0 and half>eps and cap>eps
        assert abs(mid-half-cap-float(ref['lo_minus_cap']))<=4*eps
        z=1.959963984540054
        def gain(m,h,c):return (z/h)**2*c*(2*m-c)
        lo=gain(mid-eps,half+eps,cap-eps)
        hi=gain(mid+eps,half-eps,cap+eps)
        assert lo<=float(sub['score'])<=hi
        audit.append(dict(g=g,cfg=c,ref=r['ref'],j=j,case=r['case'],scope=r['scope'],d=r['d'],first=r['first'],
                          unique_hit=hit,estimate=sub['estimate'],covered=cov,mid=mid,half=half,cap=cap,
                          min_overflow_after_rounding=lower,score=sub['score'],score_min=lo,score_max=hi))
    assert n==68400 and len(audit)==105 and len(empty_keys)==80
    summary=[]; keys=set()
    for row in rows(OLD/'grid.csv'):
        if row['level']!='all':continue
        c=row['cfg']; scope=row['scope']; d=row['d']
        key=(c,scope,d)
        assert key not in keys
        keys.add(key)
        vals=bygroup[key]
        assert vals and all(row[k]==str(v) for k,v in vals.items() if k!='empty_correct')
        assert vals['unique_hit']==vals['correct_ci_n']+vals['empty_correct']
        for num,den in [('ci_coverage_correct','unique_hit'),('ci_coverage_all','n')]:
            if vals[den] and scope not in ('healthy','pair'):
                assert abs(float(row[num])-vals['covered']/vals[den])<1.e-14
            else:assert row[num]==''
        summary.append(dict(cfg=c,scope=scope,d=d,**vals,ci_coverage_correct=row['ci_coverage_correct'],
                            ci_coverage_all=row['ci_coverage_all']))
    assert len(keys)==len(bygroup)==456
    table('old_empty_check.csv',audit)
    table('old_coverage.csv',summary)
    return counts,sum(z[-1] for z in empty_keys),min(v['min_overflow_after_rounding']for v in audit),bygroup

def notes(family,moved,counts,dedup,min_overflow,bygroup):
    def costline(name):
        r=family[name,'all']
        return '|'+name+'|'+'|'.join(str(x) for x in [r['components'],r['stations'],r['support_horizontal_channels'],
                     r['support_horizontal_stations'],*[family[name,f]['support_horizontal_channels']for f in ('C1','C2','F1')]])+'|'
    def covline(name):
        r=bygroup[name,'grade','0.8']
        return '|'+name+'|'+'|'.join(str(r[k]) for k in ['n','published','empty_ci','unique_hit','empty_correct','covered'])+'|'
    support='\n'.join(costline(n)for n in ['main10_one','main10_pool','main10_random','main25_pool','main100_pool'])
    examples='\n'.join(covline(n)for n in ['fixed10_xyz','fixed10_z','main100_xyz'])
    assert counts['strong',1]==62 and counts['primary',0]==5 and counts['strong',0]==29
    return f"""# S2-03 1.0.0 原结果补充说明

本页仅核[原执行包](../work/README.md)和[独审意见 M1～M4](../review/review.md)。未改动原版推断、定阈、覆盖口径或成本。新增试验另表列示。

## M1　把 Z 受约束节点的水平分量单列

用每张图原约束后的自由度表逐条回验 216,029 条布局的槽位、物理节点号和方向。自由 Z 站均有三向自由度。原 one、pool、random 从全体自由分量中选点，可以使用 Z 受约束节点上仍自由的 X 或 Y。下表的水平分量和站数只统计这些节点。按图分别计数后相加，同站两向计两分量、一站。C1、C2、F1 列单位为分量。

|配置|总分量|总站数|受约束节点上的水平分量|涉及站数|C1|C2|F1|
|---|---:|---:|---:|---:|---:|---:|---:|
{support}

原 one 减 axis 与 pool 减 z 均含这项可选节点范围的改变。不同配置的站位可能重叠，不应跨配置累加。自由度掩码只能确认运动约束，无法单凭该掩码确定真实支座型式、摩擦、施工可达性或安装价格。

[逐图完整成本](old_cost.csv)沿用原 1,740 行及其状态，附加 support_horizontal_channels、support_horizontal_stations、方向分项及三向站计数。30 个不可实施格保持空值。[分族汇总](old_support_by_family.csv)只含可实施格。

## M2　空区间和覆盖分母同时报告

逐条核对 68,400 条旧提交与评分。105 个空区间含强档 91、主档 5、健康 8、双杆 1，按图、模型引用与匿名案例去重后为 80 个。强档中有 62 条唯一正确，均在 80% 折减边界，去重复用后为 {dedup} 条。其点估计误差至多为一个浮点间距。主档的 5 个空区间均出现在错首选，未改变正确首选覆盖的分子或分母。

下表只看 80% 折减，覆盖率的分子为“已覆盖”，条件分母为“正确首选”，全档分母为“总例数”。空区间不算覆盖。分母保留空区间，不能仅用非空数作为分母。没有证据可将这 62 条直接改判为覆盖。

|配置|总例数|发布|全部空区间|正确首选|正确中空区间|已覆盖|
|---|---:|---:|---:|---:|---:|---:|
{examples}

[分档覆盖表](old_coverage.csv)给出 57 配置各 8 个汇总切片，grade 与 primary 或 strong 重叠。正确首选内空区间为 empty_correct，全部空区间为 empty_ci。healthy 和 pair 没有单杆覆盖率。

越界机制核算取[独审导出的六位小数](../review/empty_ci_audit.csv)作为输入，并以原始未四舍五入的提交分数复核一致性。令 m 为无约束线性系数估计，h 为半宽，c 为物理上界。所有空区间均满足 m−h&gt;c，按三个量各半个末位的舍入误差保守扣除后，最小剩余越界为 {min_overflow:.7g}。此时约束拟合取上界，改善分数为 (1.959963984540054/h)² c(2m−c)。105 条提交分数均落在由三个量舍入误差推得的上下界之间。见[逐例核算](old_empty_check.csv)。本核查依赖独审提供的中间量，未二次求解原结构。

## M3　区分 XYZ 的贪心选序与输入序

原 XYZ 的 selection_rank 按同配置 site 的贪心站序逐站展开 X、Y、Z。input_rank 按 slot0 升序，也即按 node_index0 升序逐站展开 X、Y、Z。两类序号均从 1 起。每个分量依次输入 C06、W+X。复算观测、模型指纹和输入摘要时按 input_rank 排列。已逐条验证原 210 个 XYZ 图与配置组合，其中 {moved} 组两种站序不同。[逐图站序](old_xyz_order.csv)使用从 0 起的节点表索引。

## M4　计时只用于并发量级参考

旧版 submit 的会话时间戳最多重叠 3 组，每组包含一个适配器和一个单线程推断进程。每个模型先用 4 例各按正反序回放一次，共 8 次。46,600 条正式计时来自 1,165 个不同模型，每模型 40 例，未重复计入预热探针。耗时为进程内时钟测量的单例白化、搜索和判决时长，不含初始化、模型准备、传输或定阈。

优先查 [old_cost.csv](old_cost.csv) 每图每配置的中位数和 P95，复用项按同图 ref 取同一组计时。[old_timing.csv](old_timing.csv)回验原总览跨 30 张图混合的每配置 1,200 个计时分位数。规模、并发及缓存状态均影响耗时，不依据微秒差异给方案排名。

原版勘误仅需在本版目录执行 python -I -B corrections.py。原始来源与输出摘要、单线程回读、峰值内存与墙钟见[核查记录](old_audit.json)。
"""

if __name__=='__main__':
    s=time.perf_counter()
    log=start()
    inputs_ready()
    family,moved=physical_and_runtime()
    counts,dedup,min_overflow,groups=coverage()
    export('old_notes.md',notes(family,moved,counts,dedup,min_overflow,groups).encode('utf-8'))
    assert set(inputs)=={rel(p)for p in spec}
    for n,h in list(inputs.items()):assert sha((BASE/n).read_bytes())==h
    for n,h in outputs.items():assert sha((BASE/n).read_bytes())==h
    log.update(end=now(),after=thread_state(),elapsed_s=time.perf_counter()-s,
               windows_peak_mib=psutil.Process().memory_info().peak_wset/2**20,
               inputs=inputs,outputs=dict(outputs),input_recheck=True,project_opens_before_log=dict(opens),
               status='PASS',identity='old package and its review only',directory_base='S2-03')
    assert log['windows_peak_mib']<3584 and log['elapsed_s']<5400
    if not (W/'old_audit.json').exists():
        export('old_audit.json',(json.dumps(log,ensure_ascii=False,indent=2)+'\n').encode())
    else:
        prev=json.loads((W/'old_audit.json').read_bytes())
        assert prev['inputs']==inputs and prev['outputs']==outputs
    print('PASS',len(inputs),len(log['outputs']),round(log['elapsed_s'],3),round(log['windows_peak_mib'],3))
