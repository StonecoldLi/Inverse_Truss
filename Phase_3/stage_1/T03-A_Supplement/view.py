"""Standalone HTML diagnostic. Only consumes aggregate records. -I -B view.py create|verify"""
from pathlib import Path
import csv,sys,json
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
D=Path(__file__).resolve().parent
def read(f):
    with (D/(f+'.csv')).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def pct(n,total):return f'{100*int(n)/int(total):.1f}%'
def bar(name,n,total,tone=''):
    return f'<div class="bar"><span>{name}</span><div class="bg"><div class="{tone}" style="width:{pct(n,total)}"></div></div><b>{n} / {total}</b></div>'
def switch(name,panels):
    return '<div class="tabs">'+''.join(
      f'<input type="radio" id="{name}{i}" name="{name}" '+('checked' if i==0 else '')+
      f'><label for="{name}{i}">{title}</label><div class="panel">{html}</div>'
      for i,(title,html) in enumerate(panels))+'</div>'
css="""
*{box-sizing:border-box}body{margin:0;background:#f3f5f3;color:#152f38;font:16px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:920px;margin:auto;padding:5vh 4vw}header{padding:0 10px 22px}article{border:1px solid #d9e1df;background:white;padding:24px 4%;margin-bottom:18px;border-radius:14px}
h1,h2,h3,p{margin:0 0 12px}h1{font-size:clamp(24px,4vw,34px)}h2{font-size:21px}h3{font-size:17px}p,footer{color:#455f67;font-size:15px}
small{letter-spacing:1px;color:#00766c;font-weight:bold}strong{color:#b33b19;font-size:27px}b{font-weight:600;text-align:right}
.tabs{display:flex;flex-wrap:wrap;gap:6px}.tabs input{position:absolute;opacity:0;width:1px}.tabs input:focus-visible+label{outline:3px solid #e88728}
label{cursor:pointer;background:#ecf1f0;padding:5px 12px;border-radius:7px;font-size:14px}.tabs input:checked+label{color:white;background:#0e5c5c}
.panel{display:none;order:1;width:100%;margin:12px 0 0}.tabs input:checked+label+.panel{display:block}
.bar{display:grid;grid-template-columns:105px 1fr 90px;align-items:center;gap:8px;font-size:15px;margin:8px 0}
.bg{background:#e9efee;height:14px;border-radius:2px;overflow:hidden}.bg div{background:#07796d;height:100%}.bg .risk{background:#c4582c}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:20px}.grid .bar{grid-template-columns:44px 1fr 77px}
table{border-collapse:collapse;text-align:right;width:100%;font-size:15px}td,th{padding:6px 3px;border-bottom:1px solid #e1e7e6}th:first-child,td:first-child{text-align:left}
aside{overflow:auto}a{color:#046c6c}footer{padding:4px 8px 20px}@media(max-width:680px){.grid{grid-template-columns:1fr}.bar{font-size:14px;grid-template-columns:95px 1fr 76px}td,th{white-space:nowrap}main{padding:24px 3vw}}
"""
out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>T03-A｜从计算精度到可观测性</title><style>'+css+'''</style><main>
<header><small>PHASE 3　/　T03-A　　开发核验　·　2026-12-22</small><h1>计算吻合后，损伤信号还剩多少？</h1>
<p>切换下方选项，分别查看求解器、导出精度、观测噪声和模型偏差。各项使用不同分母。</p></header>
<article><h2>01　同杆同载，两个程序的位移差有多大？</h2>
<p>三张开发图各选一根杆，C06 和 W+X 合并。每行比较两个程序各自减去健康态后的测点位移向量。单位为 mm。</p>
<aside><table><tr><th>母图 · 杆号</th><th>降模量</th><th>Python 增量范数</th><th>两程序差范数</th><th>主噪 D₀</th></tr>''']
for q in sorted(read('results/same_member'),key=lambda t:(t['g'],float(t['d']))):
    if q['noise']!='main':continue
    out.append(f"<tr><td>{q['tag'][4:-3]} · {q['member']}</td><td>{float(q['d']):.0%}</td><td>{float(q['python_signal_mm']):.6f}</td><td>{float(q['increment_gap_mm']):.2e}</td><td>{float(q['D0_python']):.3f}</td></tr>")
out.append('''</table></aside><p>主噪 D₀ 由真实增量分载除以差分标准差后合并求范数，仅作离线分析。ANSYS 原生轴力增量另有 12/12 超差。</p></article>
<article><h2>02　先舍入位移再做差，会丢掉多少信号？</h2>
<p>选取绝对位移的导出步长。对 360 个无噪主档状态，只模拟 C06 的输出精度。各状态的原始增量范数均超过 10⁻⁸ mm。</p>''')
panels=[]
for q in read('diagnostics/by_step'):
    n=q['n'];lost=q['lost']
    panels.append((q['step_mm']+' mm',f'<h3><strong>{pct(lost,n)}</strong> 的状态在所有 C06 测点差分归零</h3>'+
        bar('差分全零',lost,n,'risk')+bar('误差 ≥ 信号',q['error_gte_signal'],n,'risk')))
out.append(switch('step',panels)+'''<p>误差和信号均取测点向量二范数，第二项包含第一项。0.1 mm 来自历史 MST 样板的组合位移文本。此处无新增 MST 作业，未模拟纯风读数或重评定位。</p></article>
<article><h2>03　保留高精度，改变观测噪声后能否定位？</h2><p>与上一项分开计算。沿用两载原始预测，每档各 360 个健康、360 个损伤，低信号样例仍在分母内。</p>''')
panels=[]
for lab,noise in [('主噪声','main'),('固定 0.01 mm','fixed')]:
    v=[q for q in read('diagnostics/by_noise') if q['subset']=='all' and q['noise']==noise]
    panels.append((lab,'<div class="grid">'+''.join('<div><h3>'+what+'</h3>'+''.join(bar(q['method'],q[col],q[n],tone) for q in v)+'</div>' for what,col,n,tone in [('全例有效前三','top','n',''),('健康误警','false_alarm','health_n','risk')])+'</div>'))
out.append(switch('noise',panels)+'''<p>报警且真杆进入前三才算命中。A0 全杆物理匹配，B 为种子 11 的 100 步网络，C10 用 B 提名十杆后复核。两档分别定阈。</p></article>
<article><h2>04　偏差未建模时，健康状态会报警吗？</h2><p>25 张训练图的同图留出组，三类偏差沿用同一批 50 个健康参考。A1 只覆盖预设的干扰形式。</p>''')
panels=[]
for q in read('diagnostics/by_bias'):
    if q['kind']!='healthy':continue
    label={'support':'未见支承','drift':'零漂','load':'荷载倍率'}[q['effect']]
    panels.append((label,bar('A0 误警',q['A0_alarm'],q['n'],'risk')+bar('A1 误警',q['A1_alarm'],q['n'],'risk')))
out.append(switch('bias',panels[::-1])+'''<p>这是预设偏差的压力测试，不能作为现场误警率。</p></article>
<footer><a href="README.md">核验报告</a>　<a href="transfer_plan.md">工程数据与训练方案</a>　<a href="results/same_member.csv">同杆数据</a>　<a href="diagnostics/by_step.csv">舍入数据</a></footer></main></html>''')
page=''.join(out).encode('utf-8')
dest=D/'evidence.html'
assert sys.argv[1:] in (['create'],['verify'])
if sys.argv[1]=='create':
    with dest.open('xb') as fp:fp.write(page)
else:assert dest.read_bytes()==page
print('view',len(page))
