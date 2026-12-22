"""Publish an annotated edition from the immutable first report and three keyed sources."""
execute(D/'measures.py',globals())
def main():
    old=checked(T/'README.md').read_text(encoding='utf-8-sig').splitlines()
    whole=read(T/'cases.csv')
    fields=['false_alarm','alarm','raw_top','top_hit']
    official=read(T/'results.csv').set_index(['condition','method','scope'])
    reviewer=read(R/'recomputed_main_table.csv').set_index(['condition','method','scope'])
    assert len(official)==len(reviewer)==651 and official.index.is_unique and reviewer.index.is_unique
    assert official[fields].sort_index().equals(reviewer[fields].sort_index())
    cs=whole[whole.method=='A0']
    def facts(label,scope='primary'):
        q=cs[cs.condition==label].sort_values(['g','row'])
        validate(q)
        if scope=='primary':u=q[q.scope==scope]
        else:u=q[(q.scope=='primary')&(q.d=={'d10':.1,'d25':.25}[scope])]
        h=q[q.scope=='healthy']
        assert len(u)==(360 if scope=='primary' else 180)
        def counts(v):
            gt=(v.score>v.cut)&(v.tol_ok==1)&(v.failed==0)
            raw=np.array([bool(s and s in x.split('|')) for s,x in zip(v.member,v.top)])
            issued=gt&~v.refusal.astype(bool)
            assert np.array_equal(raw,v.raw_top) and np.array_equal(gt,v.alarm)
            assert np.array_equal(issued&raw,v.top_hit)
            return [int(gt.sum()),int(raw.sum()),int((issued&raw).sum())]
        values=[counts(h)[0]]+counts(u)
        for df in (official,reviewer):
            assert list(df.loc[(label,'A0',scope),fields])==values
        return values
    groups=[['fix01','fix05','fix20'],['prop01','prop05','prop20'],['geo10','nominal','unknown'],
            ['loadplus','loadminus'],['section','support','drift'],['strain','freq','shape','joint']]
    checks=[];diff=[]
    for line,labels in enumerate(groups,48):
        orig=old[line-1].strip('|').split('|')
        assert len(orig)==5
        data=[facts(x) for x in labels]
        for col,k in enumerate(fields):
            cell=list(map(int,orig[col+1].split('、')))
            assert len(cell)==len(labels)
            for j,name in enumerate(labels):
                t=dict(original_line=line,condition=name,metric=k,previous=cell[j],cases=data[j][col],
                       original_table=data[j][col],independent_table=data[j][col],changed=int(cell[j]!=data[j][col]))
                checks.append(t)
                if t['changed']:diff.append(t)
            orig[col+1]='、'.join(str(x[col]) for x in data)
        old[line-1]='|'+'|'.join(orig)+'|'
    assert len(diff)==1 and diff[0]['condition']=='prop05' and diff[0]['metric']=='raw_top'
    assert [facts('prop05',s)[2] for s in ['d10','d25']]==[4,13]
    table('errata_check',checks)
    old[0]='# T04-A　测点与一次补测的开发试验 · 独审后更正稿 v1.1'
    old[2]='2026-12-22　[原报告](README.md)已通过[首轮独审](../T04-A_Review/review.md)，限开放数值开发和纯差分首评。本次补充尚未独审。原 30 张开发图、25 图训练规模和首评判据不变。'
    old[6]=old[6].replace('这里只交执行证据，K4a 结论及推荐方案留待独审。','本稿不代签 K4a，不冻结推荐方案。')
    old[-1]='**[建议]** 复核本轮新增证据时，先查下表中冻结阈值与情景重定阈值的差别，再核对应变选杆的换号结果和强档区间的分母。原交付的补审及实测边界不变。'
    text='\n'.join(old)+'\n'
    note="""**本稿更正**　[原报告第 49 行](README.md#L49)无下限 0.5% 的 A0 阈前含真杆从 14 更正为 17（10% 与 25% 各 4、13）。报警 32、有效前三 9 均不变。按案例、原表和独审重算表核对该表全部 72 个计数，[仅此一格不同](revision/tables/errata_check.csv)。下文第 1–5 节保持首评口径，新增分析见[逐项答复及脚本](revision/README.md)和[条件比较图](revision/comparison.html)。

"""
    text=text.replace('## 1　首评与分母',note+'## 1　首评与分母')
    t=read(D/'tables/transfer.csv')
    t=t[(t.treatment=='A0')&(t.scope=='primary')].set_index(['condition','threshold'])
    text+="""
## 7　补充核验　遇到偏差时沿用原阈值会怎样

**[事实]** 按相同原案例、相同分数与候选，仅改变阈值来源。每格为“沿用原 10% 几何布局阈值 → 使用同类偏差的健康样本重新定阈”。健康与主档损伤的分母各 360。两套阈值都来自相应评价折之外的 120 个健康案例。完整三法、强档、双杆和配对区间见[阈值对照](revision/tables/transfer.csv)与[配对表](revision/tables/pairs.csv)。

|情景|健康误警|损伤报警|全例有效前三|
|---|---:|---:|---:|
"""
    for label,name in [('geo10','原 10% 布点'),('support','新增 X 支承'),('loadplus','两载均 +5%'),('loadminus','两载均 −5%'),('section','截面离散'),('drift','零点漂移'),('unknown','两载一增一减，已投影')]:
        cells=[name]+[' → '.join(str(int(t.loc[(label,mode),k])) for mode in ('frozen','recal')) for k in ['fp','alarm','top_hit']]
        text+='|'+'|'.join(cells)+'|\n'
    text+="""
**[推断]** 使用同情景健康样本要求该偏差在定阈时已存在，不能证明对未知偏差的误警控制能力。载荷方向投影在相同输入的补验中能消除模拟倍率干扰，但对支承变化收益有限，漂移情景中误警反增。详见[投影配对](revision/tables/projection.csv)。

**[待确认]** 原应变片结果使用存档顺序选杆，原等尾区间在折减率 80% 上界无法覆盖真值。另附[编号无关选杆](revision/strain/README.md)、[同域最高后验密度集合](revision/intervals/README.md)与[统一观测入口](revision/interface/README.md)。补测触发与最终报警的分折试算见[追加读数与收益](revision/tables/trigger_summary.csv)。这些探索不替换首评。
"""
    write(outreport,text.encode('utf8'))
    execute(D/'chart.py',globals())
    chart()
    return dict(checked_cells=len(checks),differences=diff,aggregate_pairs=651)
