"""Two companion pages for matched 384-reading trials."""
from pathlib import Path
import csv,json
def extend(ui):
 page,h,p,note,source,table,pct,num=ui.page,ui.h,ui.p,ui.note,ui.source,ui.table,ui.pct,ui.num
 root=ui.D/'附录/单站换载核查'
 def rows(n):
  with (root/'输出'/(n+'.csv')).open(encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
 cond=rows('conditional');pair=rows('paired');diag=rows('diagnostic')
 assert len(cond)==1818 and len(pair)==906 and len(diag)==300
 def keyed(r):return {(z['scope'],z['method'],z['member1']):z for z in r if z['scope']!='severity'}
 obs=keyed(cond);pairs=keyed(pair);dis={(d['method'],int(d['member1'])):d for d in diag}
 assert len(obs)==468 and len(pairs)==231 and len(dis)==300
 def d(v,k=2):return f'{float(v):.{k}f}'
 def ran(r,a,b,k=2):return pct(r[a],k)+'～'+pct(r[b],k)
 def result(a,b):return '通过' if a['target_met']==b['target_met']=='1'else '误警超限'if a['target_met']=='0' else '命中不足'
 page(61,'只设一个三向站时，换载能否替代复测','G100 的 12 号站只读 384 个位移标量。重复独立时，两套布置都通过总体检验。实际相关系数为 0.10 时，沿用原阈值会误报，重新定阈后两套布置均未达到命中要求。')
 h('同一损伤、同一批共用载位读数')
 p('每载竖向 10 kN，单帧标准差 1.25 μm。四载在 4、11、13、17 号节点各测 16 对。八载保留这四处的前 8 对，在 7、8、10、16 号各补 8 对。每对为同一荷载下健康与当前各一帧。此处固定力、温度和支座，未附加反力限制。')
 p('I 为独立重复。U 将同状态、同载、同向的重复误差设为等相关 0.10，仍按独立误差计分。两者均沿用原阈值。R 用 U 的读数，按已知相关系数计分，并另用 262 144 例健康响应的 96% 分位数定阈。')
 h('分开检查健康误警和损伤命中')
 b=[]
 for k in ('I4','I8','U4','U8','R4','R8'):
  a=obs['healthy',k,''];z=obs['overall',k,'']
  b.append([k,num(a['success']),pct(a['rate']),pct(a['hi']),num(z['success']),pct(z['rate']),ran(z,'lo','hi'),result(a,z)])
 table([13,20,17,17,20,18,33,24],['方案','误警数','误警\n率 / %','误警\n上限 / %','命中数','命中\n率 / %','命中区间\n/ %','判定'],b,sz=9.8,lh=15.1,margin=1.3,marks=(3,4))
 note('尾数 4、8 表示载位数。健康分母 262 144，损伤分母 524 288。三类杆等概率、类内等概率，折减 10%～25% 均匀。未报警和真杆未进入前三都算失败。')
 h('八载增加了哪些命中，又丢失了多少')
 b=[]
 for k in 'IUR':
  a=pairs['overall',k,''];count=[sum(u['scope']=='member'and u['method']==k and u['comparison']==v for u in pair)for v in ('gain','loss','undecided')]
  b.append([k,num(a['gain']),num(a['loss']),pct(a['delta'],3),ran(a,'delta_lo','delta_hi',3),' / '.join(str(x)for x in count)])
 table([16,22,22,27,36,39],['误差','新增 / 例','丢失 / 例','净增\n/ 百分点','净增区间\n/ 百分点','杆数\n升 / 降 / 未定'],b,sz=9.9,lh=15.2,margin=1.3)
 p('另对 75 根杆逐根抽取 65 536 例。合并逐杆、分档与定点试验，本批共 3 630 项比例，用置信度 95% 的同时区间，每尾取 0.05/(2×3 630) 的二项精确界。新增与丢失分别取界，再用下限减上限、上限减下限，得到配对差区间。')
 source('附录/单站换载核查中的设计说明、protocol.json、输出/conditional 和 paired。布置来自 Budget_020、022。')
 page(62,'哪些腹杆受益，哪些更易漏检','对同一测站，增加载位也会减少每载重复数。关键在于新载位能否使待查杆产生可分辨的响应。对重点复核的杆件，宜先看逐杆结果，再定载位。')
 ui.picture('single_station',160)
 note('图 2　重复独立时各杆在 10%～25% 折减范围的平均差。柱端细线为同时区间。四载有 42 根、八载有 44 根的命中下限达到 80%，两套布置均有杆件未达标。')
 h('沿用同一测站时，未必能同步放大所有杆的信号')
 b=[]
 for j in (38,52,61):
  a=pairs['member','I',str(j)]
  t,u=[dis[k,j]for k in ('I4','I8')]
  b.append([str(j),*[pct(obs['member',k,str(j)]['rate']) for k in ('I4','I8')],ran(a,'delta_lo','delta_hi'),*[d(t[n])+' / '+d(u[n]) for n in ('signal_norm','separation')],t['near_member1']+' / '+u['near_member1']])
 table([15,18,18,34,26,27,24],['杆号','四载\n命中 / %','八载\n命中 / %','配对差区间\n/ 百分点','健康距离\n四 / 八','另杆距离\n四 / 八','最近另杆\n四 / 八'],b,sz=9.8,lh=15.1,margin=1.2)
 note('命中率对折减幅度取平均。右三列固定真杆折减 17.5%。以各分量的差分标准差为单位，分别计算到健康和到其他杆在 10%～25% 折减下的最近距离。')
 p('重复独立时，差分标准差由 0.442 增至 0.625 μm。52 号杆的新增信号足以抵消损失，61 号杆却更接近健康和 55 号杆。八载下即使预知 61 号杆折减 17.5%，在 5% 误警下只做检出，功效上限也仅有 67.61%。R 中 52、61 号分别增 86.22、减 8.17 个百分点。U 中最大增减为 52 号增 55.91、34 号减 21.42 个百分点，但误警超限。')
 h('单看 38 号杆折减 17.5% 的情形')
 p('无噪声接口检查曾发现两个方案对该例的报警不同。另取 65 536 例有噪声响应，四载与八载的命中率在 I 中为 42.20%、64.63%，在 U 中为 44.70%、61.52%，在 R 中为 6.62%、34.65%。I 新增 20 891 例、丢失 6 188 例，增幅区间为 21.14～23.72 个百分点。该定点例用于解释差异。')
 source('附录/单站换载核查/逐杆对照及输出/diagnostic。对 300 项最近杆独立重算，CPU 与 GPU 的报警和名单逐项相同。')

