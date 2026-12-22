"""Standalone local viewer for the checked summary tables."""
from pathlib import Path
import csv,json,hashlib
root=Path(__file__).resolve().parent
def data(filename):
    with (root/'tables'/(filename+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
axis=data('noise_and_scale')
risk=data('ranking_summary')
pairs=[r for r in data('contrasts_by_stratum') if r['left'].endswith('R3_mean') and r['metric'] in ['top_avg','fp','first_avg'] and r['right'].endswith(('M3','Role3'))]
assert len(axis)==200 and len(risk)==40 and len(pairs)==120
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>全杆定位与误警 · T03-B 复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#152f40;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1110px;margin:auto;padding:30px 24px 56px}
h1{font-size:clamp(26px,4vw,38px);margin:8px 0;line-height:1.3}h2{margin:0;font-size:21px}
section,header{padding:24px;background:white;border:1px solid #d5dfe4;border-radius:12px;margin-bottom:16px}
header{background:#12364c;color:#fff;border:0}header p{color:#d4e6ee;margin-bottom:0}
small{color:#8bdece;letter-spacing:.08em}p{font-size:15px;margin:8px 0 14px;color:#3f5968}
label{font-size:14px;margin-right:14px;display:inline-block;margin-bottom:10px}select{color:#163e52;border:1px solid #9db5c3;border-radius:5px;background:white;padding:7px;font-size:15px}
.area{overflow:auto}table{width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{border-bottom:1px solid #dce6eb;text-align:right;padding:8px}th{background:#edf3f5}
td:first-child,th:first-child{text-align:left}tr.anchor{background:#f0f8f6;font-weight:bold}tr:hover{background:#faf4e6}
.bar{display:inline-block;border-radius:2px;background:#087d72;height:10px;vertical-align:middle}
label span{margin-right:6px}a{color:#09645c} .tip{padding:10px 14px;background:#fff6dc;border-left:3px solid #b37a22}
#pop{font-weight:bold;color:#0c675d}.muted{color:#566b76;font-size:13px}summary{cursor:pointer}noscript{color:#702a12}
@media(max-width:600px){main{padding:10px}section,header{padding:14px}th,td{padding:7px}}
</style>
<main>
<header><small>PHASE 3　/　STAGE 1　/　T03-B　　执行侧复核</small>
<h1>多找回的杆位，伴随多少误警？</h1>
<p>30 张开发图 · C06 与 W+X · 单例差分 · 主档 10% 与 25% · 既有预测与既有阈值</p></header>
<section><h2>全杆结果</h2><p>按母图等权，图内三类杆与两个折减档等权。主噪声逐载取健康竖向 RMS 的 0.5% 和 0.01 mm 中较大值。</p>
<label><span>条件</span><select id="noise"><option value="main">主噪声</option><option value="fixed">固定 0.01 mm</option></select></label>
<label><span>母图</span><select id="group"><option value="all">全部 30 图</option><option value="floor2">两载已在噪声下限</option><option value="floor1">仅一载已在下限</option><option value="floor0">两载均高于下限</option><option value="changed">至少一载高于下限</option>
<option>S1</option><option>S2</option><option>S3</option><option>S4</option><option>S5</option></select></label>
<noscript>请启用本地脚本，或查看页尾的原始数据表。</noscript>
<p id="pop" aria-live="polite"></p>
<div class="area"><table><thead><tr><th>方法</th><th>健康误警</th><th>损伤报警</th><th>报警前入三</th><th>报警后入三</th><th>全例有效前三</th><th>唯一正确</th><th>平均 L1</th></tr></thead><tbody id="score"></tbody></table></div>
<p class="muted">各率单位为 %，条长在当前表内按最高有效前三归一。报警后入三为加权有效前三除以加权报警率。R3 均值先在图内平均种子，未合并签发。L1 为全例损失向量绝对误差之和的平均值。</p>
<p class="tip" id="note"></p>
<h2>R3 相对两种先验的配对差</h2>
<p>单位为百分点，正值表示 R3 数值更高。误警一列越低越好。方括号为 2,000 次母图配对重抽的 95% 描述区间，少于 10 图只列点估计。</p>
<div class="area"><table><thead><tr><th>对照</th><th>有效前三差</th><th>误警差</th><th>唯一正确差</th><th>前三得 / 失 / 平图数</th></tr></thead><tbody id="contrast"></tbody></table></div>
</section>
<section><h2>换一组健康参考，排序差异还在吗？</h2><p id="ranklabel"></p>
<div class="area"><table><thead><tr><th>联合排序量，%</th><th>同折十图</th><th>同折其余九图</th><th>仅本图</th></tr></thead><tbody id="rank"></tbody></table></div>
<p>只有具备报警资格且真杆进入前三才得分。每例取其战胜最高 5% 健康分的比例，同分计半。此量概括一段误警范围，不能当成误警率恰好 5% 时的命中率。后两栏为事后敏感性分析。</p>
</section>
<section><h2>如何解释</h2>
<p>原开发抽样每图只抽 6 杆。主噪声 360 例中，B 三个种子均为零，A0 为 6。R3 每个种子比 M3 多中相同两例，其中一例仅改变报警。全杆复查仍使用原母图。</p>
<p>保留 A0 主参考、Simple 与 P10 成本对照。M3 检验小折减先验，Role3 加入杆类等权，R3 在 M3 上训练残差修正。后三者保留开发探索身份。</p>
<a href="README.md">交接说明</a>　<a href="tables/census_summary.csv">全杆计数</a>　<a href="tables/contrasts_by_stratum.csv">分组差值</a>　<a href="tables/third_cross.csv">第三载反例统计</a>　<a href="tables/ranking_pairs.csv">排序对照</a></section>
</main><script>
const [data,comparisons,risk]=@@DATA@@;
const $=id=>document.getElementById(id);
const names=['A0','Simple','P10','U3','M3','Role3','R3_mean','R3_11','R3_29','R3_47'];
const label=k=>k.replace('R3_mean','R3 均值').replace('R3_','R3 · ');
const pct=v=>(100*v).toFixed(3);
const num=v=>(v>0?'+':'')+Number(v).toFixed(3);
const ci=r=>num(r.mean)+(r.lo===''?'':' ['+num(r.lo)+', '+num(r.hi)+']');
function line(cols,mark){return '<tr'+(mark?' class="anchor"':'')+'><td>'+cols.join('</td><td>')+'</td></tr>'}
function show(){
const axis=$('group').value,noise=$('noise').value;
const q=data.filter(r=>r.axis===axis&&r.noise===noise);
const max=Math.max(...q.map(r=>+r.top_avg));
$('pop').textContent=q[0].graphs+' 图　·　'+Number(q[0].n).toLocaleString()+' 条损伤观察　·　'+Number(q[0].healthy).toLocaleString()+' 条重复健康观察 / 方法';
$('score').innerHTML=names.map(k=>{const r=q.find(x=>x.method===k);return line([label(k),pct(r.fp),pct(r.alarm_avg),pct(r.raw_avg),+r.alarm_avg?pct(r.top_avg/r.alarm_avg):'—','<i class="bar" style="width:'+Math.round(88*r.top_avg/max)+'px"></i>　'+pct(r.top_avg),pct(r.first_avg),Number(r.l1_sum_avg).toFixed(4)],k==='R3_mean')}).join('');
$('note').textContent=axis==='floor2'?'g25、g26、g28 两载输入均相同。改变噪声组后，M3 的 3,552 个损伤状态有 139 个报警变化，16 个有效前三变化，全部来自阈值。':'主噪与固定组分别定阈。跨噪声比较同时包含读数和阈值的影响。分组只用于事后诊断。';
$('contrast').innerHTML=['M3','Role3'].map(k=>{const sub=comparisons.filter(r=>r.axis===axis&&r.left===noise+'_R3_mean'&&r.right===noise+'_'+k);
const [a,b,c]=['top_avg','fp','first_avg'].map(m=>sub.find(r=>r.metric===m));return line(['R3 − '+k,ci(a),ci(b),ci(c),a.plus+' / '+a.minus+' / '+(a.graphs-a.plus-a.minus)])}).join('');
$('ranklabel').textContent=(noise==='main'?'主噪声':'固定噪声')+' · 本表始终使用全部 30 图，与上方母图筛选分开。';
$('rank').innerHTML=['M3','Role3','R3_mean'].map(k=>{const r=risk.find(x=>x.exposure==='all'&&x.noise===noise&&x.method===k);return line([label(k),pct(r.pooled10),pct(r.peers9),pct(r.own1)],k==='R3_mean')}).join('');
}
$('noise').onchange=$('group').onchange=show;show();
</script></html>
"""
text=page.replace('@@DATA@@',json.dumps([axis,pairs,risk],separators=(',',':'),allow_nan=False))
dest=root/'report.html'
buf=text.encode()
if dest.exists():assert dest.read_bytes()==buf
else:dest.write_bytes(buf)
print(dest.name,len(buf),hashlib.sha256(buf).hexdigest())
