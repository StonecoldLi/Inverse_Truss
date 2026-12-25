"""Small standalone data view of the supplemental tables, with no remote resources."""
from pathlib import Path
import csv,os,sys
S=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
def guard(event,a):
    if event!='open' or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0]))).resolve()
    write=bool(a[2]&(os.O_CREAT|os.O_TRUNC|os.O_RDWR|os.O_APPEND|os.O_WRONLY))
    if write and p!=S/'brief.html':raise PermissionError(p)
    if not write and p.is_relative_to(S.parents[3]) and not (p.parent==S/'data' or p==S/'brief.html'):raise PermissionError(p)
sys.addaudithook(guard)
def read(file):
    with (S/'data'/(file+'.csv')).open(encoding='utf8')as s:return list(csv.DictReader(s))
metrics={r['layout']+'_'+r['method']:r for r in read('results')}
cost={r['strategy']:r for r in read('costs')}
groups={(r['strategy'],r['group']):r for r in read('groups')}
methods={'8_guide_V':'8 点 · 三杆精测','72_node':'72 点 · 仅节点','72_guide_G':'72 点 · 三杆位形','72_pair':'按可分对数追加','72_matched':'同批追加首选','72_first':'逐例追加首选'}
a=[];b=[]
for k,name in methods.items():
    r=metrics[k];c=cost[k]
    assert int(c['max'])<=488
    fmt=' class="equal"' if k in ('72_pair','72_matched')else ''
    n=int(r['hit3']);w=int(r['joint3'])
    a.append(f"""<tr{fmt}><td>{name}</td><td>{float(c['mean']):.1f} / {c['max']}</td><td>{r['false_alarm']}</td><td>{r['damaged_alarm']}</td><td>{n}</td><td>{w}</td><td>{r['mech_reject']}</td></tr>""")
    bar='';cells=''
    for label in ['M','B','BM']:
        q=groups[k,label];x=int(q['joint3'])
        bar+=f'<i class="{label}" style="width:{100*x/160:.5f}%"></i>'
        cells+=f'<td>{x}</td>'
    assert w==sum(int(groups[k,t]['joint3']) for t in ['M','B','BM'])
    b.append(f'<tr{fmt}><td>{name}</td><td class="scale"><div>{bar}</div></td>{cells}<td>{groups[k,"B_or_BM"]["joint3"]}</td></tr>')
page=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>未知弯杆定位 · 同一读数上限的比较</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f0f3f2;color:#153343;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}main{{max-width:1000px;margin:20px auto;background:white;padding:3vw 4vw;border-top:6px solid #165868}}header{{font-weight:600;letter-spacing:.08em;color:#146a60}}h1{{font-size:clamp(24px,3.3vw,34px);line-height:1.2;margin:12px 0}}h2{{font-size:19px;margin:23px 0 6px}}p{{margin:7px 0}}section{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}}th,td{{padding:.35em .65em;border-bottom:1px solid #dfe8ea}}th{{background:#173945;color:#fff;font-weight:500}}th:first-child,td:first-child{{text-align:left}}.equal{{background:#eaf5f3}}.scale{{width:37%;min-width:130px}}.scale div{{height:15px;background:#edf0f2;display:flex}}i{{display:inline-block;height:100%}}.M{{background:#839baa}}.B{{background:#b4571c}}.BM{{background:#007568}}p i{{width:12px;height:12px;margin:0 4px 0 10px}}article{{background:#faf5ec;border-left:4px solid #b4571c;padding:11px 17px;margin:16px 0}}footer,small{{color:#49606a;font-size:13px}}a{{color:#066c66;margin-right:16px}}footer{{border-top:1px solid #c8d5d9;margin-top:18px;padding-top:12px}}@media print{{body{{font-size:11pt;background:white}}main{{padding:0;margin:0}}th{{color:#173945}}*{{print-color-adjust:exact}}nav{{display:none}}}}@media(max-width:660px){{main{{margin:0;padding:20px}}table{{font-size:13px}}}}
</style></head><body><main><header>PHASE 3　/　T05b　·　审后同图探索</header>
<h1>加测一根杆，能多判断出哪些损伤？</h1>
<p>逐例给节点首选杆追加精测，与 72 点仅节点相比，定位多命中 <b>48</b> 例。若还要求机制判断正确，仅降刚度多 <b>43</b> 例，含初弯两类合计少 <b>11</b> 例。</p>
<h2>每例上限 488 个标量</h2>
<section><table><thead><tr><th>策略</th><th>读数均值 / 最大</th><th>误警</th><th>目标报警</th><th>有效前三</th><th>联合命中</th><th>机制拒答</th></tr></thead><tbody>{''.join(a)}</tbody></table></section>
<small>误警分母 336。报警、前三、联合分母 1,008。拒答分母 1,344。后三种策略均先测 72 点和三杆位形。精测为两载四片应变与端距，复用中点。</small>
<article>浅色两行对相同的 361 例各追加一杆，其他 983 例沿用位形结论。按区间可分对数选杆的联合命中比按节点首选少 9 例，同例新增 5、丢失 14。</article>
<h2>联合命中由哪些机制贡献？</h2>
<p><i class="M"></i>仅降刚度 M <i class="B"></i>仅初弯 B <i class="BM"></i>初弯兼降刚度 BM</p>
<section><table><thead><tr><th>策略</th><th>联合命中构成</th><th>M</th><th>B</th><th>BM</th><th>含弯合计</th></tr></thead><tbody>{''.join(b)}</tbody></table></section>
<small>三种机制各 336 例。含弯合计为 B 和 BM，共 672 例。联合要求报警、前三有真杆且机制正确。条形按例数同尺度绘制，满宽 160 例。</small>
<footer>单张已看过的开发图，未增加样本，未重新选阈。下弦未反转 45 例各策略均未命中。标量数不等同于安装、校准和现场工时。<nav><a href="README.md">核查说明</a><a href="data/groups.csv">分组</a><a href="data/paired.csv">逐例配对汇总</a><a href="data/costs.csv">用量</a></nav></footer></main></body></html>"""
p=S/'brief.html'
if p.exists():assert p.read_bytes()==page.encode()
else:
    with p.open('xb')as f:f.write(page.encode())
