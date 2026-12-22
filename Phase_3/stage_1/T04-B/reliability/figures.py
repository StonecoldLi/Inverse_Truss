"""Self-contained, network-free SVG and HTML reliability views."""
from xml.etree import ElementTree
from html import escape
TITLES={
 'damage': ('全杆损伤', '健康与单杆', 'p'),
 'in_joint': ('损伤且真杆入围', '健康与单杆', 'p × q'),
 'out_joint': ('损伤且真杆在名单外', '健康与单杆', 'p × (1 − q)'),
 'in_given_damage': ('已知损伤，真杆入围', '仅单杆', 'q'),
 'out_given_damage': ('已知损伤，真杆在名单外', '仅单杆', '1 − q'),
 'damage_restricted': ('限定分母内的损伤', '健康与入围单杆', 'pq / (1 − p + pq)')}
SCN={'primary':'主档 10% 与 25%','strong':'强档 50% 与 80%',**{f'd{v}':f'折减 {v}%' for v in (10,25,50,80)}}
INK='#122d46'; MUTED='#4b6478'; GRID='#d9e3e9'
RAW='#a64707'; CAL='#006b71'
FONT='Segoe UI,Microsoft YaHei,PingFang SC,Noto Sans CJK SC,sans-serif'
def view(s,z):
    event=s['event'];code=s['scope']
    name,group,formula=TITLES[event]
    label=f'{SCN[code]}　{name}，{group}共 {s["n"]} 例，事件 {s["positive"]} 例'
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 760" width="1200" height="760" role="img" aria-label="{label}" font-family="{FONT}" style="font-variant-numeric:tabular-nums"><title>{label}</title>']
    put=parts.append
    def rect(x,y,w,h,col,r=0):
        put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}" rx="{r}"/>')
    def line(x,y,u,v,col=GRID,width=1,dash='none'):
        put(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{col}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def text(x,y,t,size=16,col=INK,w=400,a='start'):
        put(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" text-anchor="{a}" fill="{col}">{escape(str(t))}</text>')
    def marker(x,y,raw,hint=''):
        put(f'<g><title>{escape(hint)}</title>')
        if raw:put(f'<circle cx="{x}" cy="{y}" r="7.8" fill="white" stroke="{RAW}" stroke-width="2.6"/>')
        else:put(f'<path d="M{x:.2f},{y-6.7:.2f}l6.7 6.7 -6.7 6.7 -6.7 -6.7Z" fill="{CAL}" stroke="white" stroke-width=".9"/>')
        put('</g>')
    rect(0,0,1200,760,'white')
    rect(0,0,1200,6,INK)
    text(36,40,'T04-B    /    geo10    /    30 张开发母图 · 折外预测',16,MUTED,600)
    text(1164,40,SCN[code],19,CAL,650,'end')
    text(36,86,name,31,INK,700)
    text(1164,83,formula,23,INK,500,'end')
    text(36,120,f'{group}共 {s["n"]} 例    ·    健康 {s["healthy"]}    ·    单杆 {s["damage"]}    ·    实际发生 {s["positive"]} 例（{s["rate"]:.2%}）',18)
    text(1164,120,'入围指真杆在报警前至多三杆名单内',16,MUTED,400,'end')
    rect(36,142,1128,97,'#f2f6f8',10)
    for x,title,num,col in [(60,'原始 Brier',f'{s["raw_brier"]:.5f}',RAW),
                           (314,'校准 Brier',f'{s["cal_brier"]:.5f}',CAL),
                           (560,'差值 · 校准减原始',f'{s["delta"]:+.5f}',INK),
                           (821,'差值的母图配对 95% 区间',f'[{s["delta_lo"]:+.5f},  {s["delta_hi"]:+.5f}]',INK)]:
        if x>60:line(x-25,160,x-25,221)
        text(x,175,title,16,MUTED,500)
        text(x,215,num,26 if x>810 else 29,col,650)
    text(39,277,'事件频率',17,INK,600)
    marker(194,271,True); text(210,277,'原始',16,RAW)
    marker(282,271,False); text(297,277,'校准',16,CAL)
    line(372,272,408,272,'#7492a4',1.8,'6,4');text(418,277,'理想一致',16,MUTED)
    left=91;top=310;side=368
    for j in range(6):
        q=j/5;x=left+side*q;y=top+side*(1-q)
        line(x,top,x,top+side);line(left,y,left+side,y)
        text(x,706,f'{q:.0%}',15,MUTED,400,'middle')
        text(left-16,y+5,f'{q:.0%}',15,MUTED,400,'end')
    line(left,top+side,left+side,top,'#7492a4',1.8,'6,4')
    text(left+side/2,737,'箱内平均预测概率',17,INK,600,'middle')
    for a in z:
        if not a['n']:continue
        raw=a['series']=='raw'
        hint=f'{"原始" if raw else "校准"}  ·  {a["n"]} 例中 {a["positive"]} 例发生，预测 {a["pred"]:.3%}，频率 {a["observed"]:.3%}'
        marker(left+side*a['pred'],top+side*(1-a['observed']),raw,hint)
    # Each row displays sample count, mean forecast and observed fraction for both series.
    text(526,277,'逐箱核对',17,INK,600)
    text(794,277,'原始',17,RAW,650,'middle');text(1040,277,'校准',17,CAL,650,'middle')
    line(675,288,914,288,RAW,2);line(920,288,1162,288,CAL,2)
    text(526,315,'概率区间',15,MUTED,500)
    anchors=[718,811,902,965,1059,1150]
    for x,t in zip(anchors,['例数','预测','频率']*2):text(x,315,t,15,MUTED,500,'end')
    for j in range(10):
        y=347+j*35.6
        if not j%2:rect(516,y-23,648,35.6,'#f2f6f8',3)
        text(526,y,f'[{j*10}%, {j*10+10}%'+(']' if j==9 else ')'),16)
        for col,m in enumerate(('raw','cal')):
            a=next(v for v in z if v['series']==m and v['bin']==j)
            for idx,k in enumerate(('n','pred','observed')):
                val=str(a[k]) if idx==0 else f'{a[k]:.1%}' if a['n'] else '—'
                text(anchors[col*3+idx],y,val,16,(CAL if col else RAW) if idx==0 else INK,600 if idx==0 else 400,'end')
    line(917,294,917,677)
    text(522,706,'两个版本使用同批病例，各按自身预测值入箱。横线表示空箱。',15,MUTED)
    text(522,737,'同一事件的 Brier 越小越好。区间按母图配对重抽 2,000 次。',15,MUTED)
    put('</svg>')
    svg=''.join(parts)
    ElementTree.fromstring(svg)
    return svg
def render(arms,bins,scopes,events,emit):
    charts=[]
    for code in scopes:
        for e in events:
            rec=next(s for s in arms if s['scope']==code and s['event']==e)
            z=[a for a in bins if a['scope']==code and a['event']==e]
            assert len(z)==20
            svg=view(rec,z)
            if code=='primary':
                emit('reliability.svg' if e=='damage' else e+'.svg',svg)
            charts.append(f'<section id="{code}-{e}">{svg}</section>')
    def options(mapping):
        return ''.join(f'<option value="{k}">{v}</option>' for k,v in mapping.items())
    page="""<!doctype html>
<html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T04-B  |  开发折外概率核对</title>
<style>
body{margin:0;background:#edf2f5;color:#122d46;font:16px/1.6 'Segoe UI','Microsoft YaHei',sans-serif}
main{max-width:1200px;margin:auto;padding:16px}
header,nav{display:flex;gap:15px;align-items:center;flex-wrap:wrap;justify-content:space-between}
h1{font-size:23px;margin:8px 0}
nav{justify-content:start;gap:10px 20px;margin:14px 0}
select,button{margin-left:6px;border:1px solid #acbec8;background:white;color:#122d46;font:inherit;min-height:36px;border-radius:5px;padding:2px 8px}
button{margin-left:auto;cursor:pointer;background:#006b71;color:white}
a{color:#00616c;text-underline-offset:3px;margin-right:1em}
article{overflow-x:auto;box-shadow:0 3px 15px #17334b10}
section{background:white;border-bottom:1px solid #c7d4db}
svg{display:block;width:100%;min-width:920px;height:auto}
p{font-size:15px;margin:10px 0;color:#324f64}
:focus-visible{outline:3px solid #bd5915}
@media print{@page{size:landscape;margin:6mm}header,nav,p{display:none}body{background:white}main{padding:0}article{overflow:visible}svg{min-width:0;max-height:96vh}section{break-after:page}}
</style>
<main>
<header><h1>同一事件下的概率校准</h1><div>
<a href="brier.csv">总体评分</a><a href="bins.csv">分箱明细</a><a href="strata.csv">分层评分</a><a href="population.csv">分母</a>
</div></header>
<nav aria-label="选择同事件对照">
<label>折减档<select id="amp">"""+options(SCN)+"""</select></label>
<label>事件<select id="ev">"""+options({k:v[0] for k,v in TITLES.items()})+"""</select></label>
<button id="save" type="button">导出本图 SVG</button>
</nav>
<noscript>脚本已关闭。下方依次显示各档全部图表。</noscript>
<article aria-live="polite">"""+'\n'.join(charts)+"""</article>
<p>p 是全杆损伤概率，q 是已知损伤时真杆入围的概率。A0 搜索全部杆件，报警前名单仅用于报告。图中包含未报警及拒答病例，限定分母按图中条件取样。</p>
<p>主档、强档各含 360 个单杆病例，每一折减档各含 180 个。涉及健康时各档复用同一批 360 个健康病例。档间损伤占比可能不同，不能将各档合并作为独立证据。</p>
<p>概率图描述已暴露开发母图的折外表现。各箱的例数和频率只作描述，配对区间保持折外预测固定。开发结果不能证明现场误警达标。</p>
</main>
<script>
const select = id => document.getElementById(id);
function key(){return select('amp').value+'-'+select('ev').value}
function show(){for(const card of document.querySelectorAll('section'))card.hidden=card.id!==key()}
select('amp').onchange=select('ev').onchange=show;
select('save').onclick=()=>{
 const data=new XMLSerializer().serializeToString(select(key()).querySelector('svg'));
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([data],{type:'image/svg+xml;charset=utf-8'}));a.download=key()+'.svg';a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};
show();
</script></html>"""
    emit('index.html',page)
