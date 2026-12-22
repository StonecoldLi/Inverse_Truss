"""Offline, linked comparison of paired counts on the original development groups."""
def chart():
    table_data={}
    for file,series in [('transfer','A0'),('projection','all')]:
        z=read(D/'tables'/(file+'.csv'))
        if series=='A0':z=z[z.treatment=='A0']
        for a in z.to_dict('records'):
            key='.'.join(a[k] for k in ['scope','condition','treatment','threshold'])
            assert key not in table_data
            table_data[key]={k:a[k] for k in ('health_n','fp','fp_lo','fp_hi','alarm','n','top_hit','top_lo','top_hi','raw_top','hit','wrong')}
    assert len(table_data)==168
    body="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>T04-A · 阈值与投影对照</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f3;color:#1a3338;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1200px;padding:4vw 3vw;margin:auto}small,b{font-variant-numeric:tabular-nums}small{color:#435a61}
h1{font-size:clamp(24px,3vw,38px);margin:6px 0;letter-spacing:.04em}p{max-width:880px;margin:6px 0 18px}
label{display:inline-grid;gap:4px;font-weight:600;margin:0 16px 12px 0}
select{font:inherit;background:white;border:1px solid #adbfbe;color:inherit;border-radius:6px;padding:9px 12px}
.panel{border:1px solid #d9e2df;background:white;border-radius:12px;overflow:auto}
table{border-collapse:collapse;width:100%;min-width:800px;text-align:left}td,th{padding:12px;vertical-align:middle}
thead{background:#183940;color:white}tbody tr+tr{border-top:1px solid #dce3df}
tbody tr:hover{background:#f3f8f6}.metric{width:32%}
.line{display:grid;grid-template-columns:1fr 82px;align-items:center;gap:10px;line-height:1.7}
.track{height:10px;position:relative;background:#f1f3f1;border-radius:2px}.bar{height:100%;border-radius:2px}
.pin{position:absolute;top:-2px;height:14px;border-left:1px dashed #6b7b77}
.em{color:#994426}.navy{color:#155a76}.flag{border-left:4px solid #155a76;padding:5px 15px;margin:16px 0}
#detail{padding:16px 0}a{color:#155a76;text-underline-offset:3px}
.legend{display:flex;gap:24px;flex-wrap:wrap;margin-bottom:8px}.legend b:before{content:"";display:inline-block;width:13px;height:10px;background:currentColor;margin-right:7px}
button{font:inherit;font-weight:bold;background:transparent;color:#164e5e;border:0;border-bottom:1px dotted #84a3ac;padding:0;cursor:pointer}
button[aria-pressed="true"]{border-color:currentColor;background:#eef6f5}
</style>
<main>
<small>PHASE 3　/　STAGE 1　/　T04-A　　独审后补充 · A0</small>
<h1>同一批测量，哪些误警可以避免？</h1>
<p>30 张开放开发图，沿用原 10% 几何测点。每个情景比较两套处理，只改变下拉框所选的一项。点击情景名称可查母图重抽区间与报警数。</p>
<label>对照方式<select id="mode"><option value="cuts">沿用原阈值与情景重定阈</option><option value="op">同一原阈值下有无投影</option><option value="matched">各自重定阈后有无投影</option></select></label>
<label>损伤范围<select id="scope"><option value="primary">主档 10% 和 25%</option><option value="strong">强档 50% 和 80%</option><option value="pair">双杆名单需找全</option></select></label>
<div class="flag" id="note"></div><div class="legend"><b class="em" id="left"></b><b class="navy" id="right"></b></div>
<div class="panel"><table><thead><tr><th>情景</th><th class="metric">健康误警　0–100%</th><th class="metric">全例有效前三　0–100%</th><th>损伤报警</th></tr></thead><tbody id="body"></tbody></table></div>
<small>橙色为第一行，蓝色为第二行。两列均从零起算，虚线为误警 5% 与有效前三 80% 的主档参考。健康案例跨档复用。双杆沿用单杆诊断名单。</small>
<div id="detail" aria-live="polite"></div>
<small>原阈值按折取无偏情景健康定阈折第 115 / 120 个分数。每个情景重新定阈需要相应偏差下的健康数据。投影对每载差分和模板同步去除名义健康响应方向。仅限开发模拟，未作现场验证。</small>
<p><a href="tables/transfer.csv">阈值对照</a>　<a href="tables/projection.csv">投影对照</a>　<a href="tables/pairs.csv">配对差及区间</a>　<a href="README.md">修订说明</a></p>
</main><script>
const data=__DATA__;
const $=s=>document.getElementById(s), cond={geo10:'原 10% 布点',support:'增加 X 支承',loadplus:'两载均 +5%',loadminus:'两载均 −5%',section:'截面离散',drift:'零点漂移',unknown:'两载 +5% 与 −5%'};
let selected='support';
const kinds={cuts:['A0.frozen','A0.recal','沿用原阈值','按情景重定阈','固定原方法与候选。末行按首评已作投影，其他行均未投影。'],op:['raw.frozen','project.frozen','无投影','投去载荷方向','同一输入、同一阈值。检查投去名义载荷方向能消除哪些干扰，也看漂移是否恶化。'],matched:['raw.recal','project.recal','无投影并重定阈','投影并重定阈','两套方法各用相应情景的健康数据定阈。差异包含处理与定阈两种影响。']};
function show(){
const [a,b,l,r,note]=kinds[$('mode').value],s=$('scope').value;
$('left').textContent=l;$('right').textContent=r;$('note').textContent=note;
const bar=(x,n,i,t)=>'<div class="line"><div class="track"><div class="bar" style="background:'+(i?'#237898':'#bd6036')+';width:'+100*x/n+'%"></div><i class="pin" style="left:'+t+'%"></i></div><b>' +x+' / '+n+'</b></div>';
const pair=k=>[a,b].map(v=>data[s+'.'+k+'.'+v]);
$('body').innerHTML=Object.entries(cond).map(([k,name])=>{
const d=pair(k),cell=f=>'<td>'+d.map(f).join('')+'</td>';
return '<tr><td><button data-key="'+k+'" aria-pressed="'+(k===selected)+'">'+name+'</button></td>'+cell((v,i)=>bar(v.fp,v.health_n,i,5))+cell((v,i)=>bar(v.top_hit,v.n,i,80))+cell(v=>'<div>'+v.alarm+' / '+v.n+'</div>')+'</tr>'}).join('');
document.querySelectorAll('button').forEach(u=>u.onclick=()=>{selected=u.dataset.key;show()});
const pct=x=>(x*100).toFixed(2)+'%', ci=(v,t)=>pct(v[t+'_lo'])+'–'+pct(v[t+'_hi']);
$('detail').innerHTML='<b>'+cond[selected]+'　·　95% 母图区间</b>'+pair(selected).map((v,i)=>'<div class="'+(i?'navy':'em')+'">'+(i?r:l)+'　误警 '+pct(v.fp/v.health_n)+' ['+ci(v,'fp')+']　有效前三 '+pct(v.top_hit/v.n)+' ['+ci(v,'top')+']　阈前已含真杆 '+v.raw_top+' / '+v.n+'</div>').join('');
}
$('mode').onchange=$('scope').onchange=show;show();
</script></html>"""
    write(D/'comparison.html',body.replace('__DATA__',json.dumps(table_data,separators=(',',':'),allow_nan=False)).encode('utf8'))
