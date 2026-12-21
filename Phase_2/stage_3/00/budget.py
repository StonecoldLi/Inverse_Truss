# -*- coding: utf-8 -*-
"""00.4. Summarize archived wall clocks. No timing of new work."""
from baseline import *

def budget():
    samples=['dev_F1_S%d_01'%i for i in (1,3,5)]
    pilot=js('02/roster.json')['nested']['25']
    single=next(t for t in pilot if parents[t]['family']=='F1' and parents[t]['scale']=='S1' and parents[t]['table_C']=='False')
    assert set(samples)<=dev and set(pilot)<=train and len(pilot)==25
    plan=js('03/plan.json')
    v=plan['versions']
    trainlog=read('03/training.csv')
    bench=js('03/logs/benchmark.json')
    prep=js('03/cache/preparation.json')
    io_rows=read('03/io.csv')
    cpu=read('03/benchmark.csv')
    gpu=read('04/speed/summary.csv')
    prod=index(read('02/production_cost.csv'),'tag')
    lines=[]
    add=lines.append
    add('# 00.4　计时样板和成本边界\n')
    add('相对 Phase_2/stage_2。只汇总既有记录，所有时长均为历史值。\n')
    add('## 名册\n')
    add('试跑复用 02/roster.json 的 nested.25，顺序等于 split_plan.csv 中 rank 1–25，已对照 02/learning/train/n25.json。旧表 C 图仅可用原健康训练视图。\n')
    for i in range(0,25,5): add(f"- {i+1}–{i+5}　"+'、'.join(pilot[i:i+5]))
    add(f"\n单图 C06 预留 {single}（按原顺序首张非表 C 的 F1-S1，{parents[single]['bars']} 杆）。三张计时探针沿用 03/benchmark.py 同形态首图，便于追溯。开发图仅作形状与耗时探针，反传使用同形合成目标与独立临时模型，不读开发真值反传，不更新或留存状态。\n")
    add('|用途|开发图|节点|杆|旧生产墙钟 s|旧生产进程峰值 MiB|读盘首遍 / 后20均值 ms|')
    add('|---|---|---:|---:|---:|---:|---:|')
    for label,t in zip(('小图','千杆','S5'),samples):
        r=parents[t]
        p=prod[t]
        io=index([z for z in io_rows if z['tag']==t],'rep')
        assert set(map(int,io))==set(range(-1,20))
        first=float(io['-1']['read_sha_unpack_s'])
        steady=mean([io[str(i)] for i in range(20)],'read_sha_unpack_s')
        add(f"|{label}|{t}|{r['nodes']}|{r['bars']}|{float(p['wall_s']):.3f}|{float(p['process_peak_MiB']):.2f}|{1000*first:.2f} / {1000*steady:.2f}|")
    add('\n02/production_cost.csv 是旧整图生产，未拆成单载开销。03/io.csv 为完整输入读取、验摘要和解包，rep=-1 前已有读入，不代表操作系统冷盘，读盘不计入下表。\n')
    add('## 历史训练和推理\n')
    add(f"03/plan.json 记录 {v['device']}，FP64，每进程 {v['threads']} 线程，{v['workers']} 进程，训练批量 {plan['batch']}。Python {v['python']}，NumPy {v['numpy']}。03/cache/preparation.json 的 160 图×50 槽准备为 {prep['wall']:.2f} s，RSS 记录 {prep['rss_MiB']:.2f} MiB。03/training.csv 的 {len(trainlog)} 作业墙钟之和为 {sum(float(r['wall_s']) for r in trainlog):.2f} s，单进程最大峰值 {max(float(r['peak_MiB']) for r in trainlog):.2f} MiB。并行两轮实耗合计 80.63 s（03/RESULTS.md）。\n")
    add('|旧 0a-H 130 图种子|更新步|训练 s|验证 s|作业墙钟 s|峰值 MiB|')
    add('|---|---:|---:|---:|---:|---:|')
    for r in trainlog:
        if r['id'].startswith('0aH_130_'):
            add('|'+r['seed']+'|'+r['step']+'|'+'|'.join(f"{float(r[k]):.3f}" for k in ('train_s','validation_s','wall_s','peak_MiB'))+'|')
    add(f"\n03/benchmark.csv 的 CPU 直接路径，LU 按批共用一次分解，0a 为 P、130 图、种子 11。表中按无缓存 / 已缓存列首遍与随后 20 次均值，单位 ms。组装、分解为无缓存 LU 稳态分项。缓存指已有 LU 分解或网络固定图特征。03/logs/benchmark.json 整批墙钟 {bench['wall_s']:.2f} s，进程峰值 {bench['peak_MiB']:.2f} MiB，不能分摊为单图峰值。\n")
    add('|尺度|载数|LU 组装|LU 分解|LU 首遍|LU 稳态|0a 首遍|0a 稳态|')
    add('|---|---:|---:|---:|---|---|---|---|')
    cached_lu=[]
    for t,n in product(samples,('1','30')):
        vals=[]
        for method in ('LU','0a_11'):
            firsts,steady=[],[]
            for cache in ('False','True'):
                runs=index([r for r in cpu if (r['tag'],r['n'],r['method'],r['cached'],r['mode'])==(t,n,method,cache,'direct')],'rep')
                assert set(map(int,runs))==set(range(-1,20))
                z=[runs[str(i)] for i in range(20)]
                if method=='LU' and cache=='False':
                    vals.extend([f'{1000*mean(z,k):.2f}' for k in ('build','factor')])
                if method=='LU' and cache=='True' and t==samples[-1]:
                    interval,total=[1000*mean(z,k) for k in ('factor','total')]
                    assert 0<=interval<=total and total>0
                    cached_lu.append(f'|{n}|{interval:.4f}|{total:.4f}|{100*interval/total:.2f}%|')
                firsts.append("%.2f"%(1000*float(runs['-1']['total'])))
                steady.append("%.2f"%(1000*mean(z,'total')))
            vals.extend([' / '.join(firsts),' / '.join(steady)])
        add('|'+parents[t]['scale']+'|'+n+'|'+'|'.join(vals)+'|')
    add('\n**缓存 LU 的计时范围。** [旧计时代码](../../stage_2/03/benchmark.py) 在缓存分支执行 `t1=start; solver=lu`，到下一次取时的间隔仍写入 `factor`。该分支复用已有分解，未调用 `splu`。这段时间包括缓存对象切换及计时边界开销，旧记录无法再拆分。保留原请求总时长，不将这段时间计为重新分解，也不从总时长中扣除。\n')
    add('下表复核 [旧计时表](../../stage_2/03/benchmark.csv) 中 dev_F1_S5_01、LU、direct、cached=True、rep=0…19。占比为两列均值之比。\n')
    add('|载数|缓存分支 factor 均值 ms|请求总时间均值 ms|占比|')
    add('|---|---:|---:|---:|')
    lines.extend(cached_lu)
    add('\n06.3 建议把缓存对象切换、实际分解和回代分别计时，并明确每次请求是否执行了分解。')
    add('\n04/speed/summary.csv 是另一批开发计时，见 04/speed/README.md、04/RESULTS.md。RTX 3060 Laptop、FP64、0a-P 种子 11，含往返传输，不含进程启动与权重加载。全图 I/O 复用 03，不能重复累加。开始时有并行 CPU 负载。\n')
    add('|尺度|载数|缓存|缓存准备 ms|前向首遍 ms|后20均值 ms|进程峰值 MiB|前向显存峰值 MiB|')
    add('|---|---:|---|---:|---:|---:|---:|---:|')
    for t,n,cache in product(samples[1:],('1','30'),('False','True')):
        r,=[r for r in gpu if (r['tag'],r['n'],r['method'],r['cached'])==(t,n,'gpu0a',cache)]
        assert r['reps']=='20' and r['seed']=='11'
        add('|'+parents[t]['scale']+'|'+n+'|'+cache+'|'+'|'.join('%.2f'%float(r[k]) for k in ('cache_setup_ms','first_ms','total_ms','rss_peak_MiB','cuda_forward_peak_MiB'))+'|')
    add('\n进程峰值为截至场景的历史值，显存为同步前向峰值已分配量。旧 GPU 表无 S1。本页不把不同批次或不同精度表现的方法作速度排名。\n')
    add('## 缺项与后续估算方法\n')
    add('- 旧 03 用固定输出基的二次统计量加速，不能推算 B1。缺新载实际读盘、新骨干构图、前反向、有效批量 16 的可行微批和累积、显存峰值及验证耗时。03.2 才在旧 25 图、种子 11 四组预热后各计 100 步，重置后各至多 1,000 步。另用千杆与 S5 探针。')
    add('- 预算量级为 4 组 × 3 种子 × 10k 或 20k，即 12 万或 24 万次更新。待测后按各组稳态步时 × 步数加百步验证、加载和启动，分列累计设备时与并发墙钟。现无可靠的新模型秒数和峰值估算。')
    add('- 06.3 才补同设备同精度端到端记录。按清单 7 张开发图、1/30 载、5 次预热和 20 次正式，分别记录首请求、读盘、组装、分解、构图、推理或多右端回代、恢复、8 基重构、同步传输与缓存建立。固定 K 多次请求的平均成本为一次准备费除以复用次数加每次请求费，训练摊销单列。无操作系统冷盘、新硬件占用及可比精度数据，暂不声称净加速。')
    verify('budget.md',('\n'.join(lines)+'\n').encode('utf-8'))

if __name__=='__main__': budget()
