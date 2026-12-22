"""Build the self-contained descriptive view from checked summary data."""
from pathlib import Path
import csv,sys,hashlib,json,datetime,time
start=time.perf_counter()
folder=Path(__file__).resolve().parent
assert folder.name=='revision' and __debug__ and sys.flags.isolated and sys.dont_write_bytecode
inputs={}
def load(p):
    b=(folder/p).read_bytes()
    inputs[p]=hashlib.sha256(b).hexdigest()
    return list(csv.DictReader(b.decode('utf-8-sig').splitlines()))
items=load('brier_sensitivity.csv')
scales=load('scale/health_scales.csv')
refusal=load('refusal/summary.csv')
iv=load('interval/summary.csv')
assert len(items)==108 and len(refusal)==88 and len(iv)==24
groups=[('primary','主档'),('strong','强档'),('d10','10%'),('d25','25%'),('d50','50%'),('d80','80%')]
views=[
('首评','按各档原例数，只应用原开发映射。合档损伤占 1/2，单档占 1/3。','cal50','raw50',0),
('统一权重','保持首评的每例预测值。所有档都按健康、损伤各半重新加权。','cal50','raw50',1),
('同步调先验','按原例数评分。合档维持原赔率，单档两种预测都改用损伤占比 1/3 的假设。','cal33','raw33',2),
('再限制斜率','在同步调先验的基础上，拟合斜率限制为至少 1。三折均在斜率 1 处取解。','floor33','raw33',3)]
def view(title,desc,test,ref,n):
    lines=[]
    for key,label in groups:
        combined=key in ('primary','strong')
        a=test.replace('33','50') if combined else test
        b=ref.replace('33','50') if combined else ref
        mix='50_50' if combined or n==1 else '67_33'
        x,=[r for r in items if (r['scope'],r['test'],r['reference'],r['mix'])==(key,a,b,mix)]
        val,lo,hi=[float(x[k]) for k in ('delta','lo','hi')]
        assert -.018<lo<=val<=hi<.018
        def pct(v):return (v+.018)*100/.036
        color='#047567' if hi<0 else '#af4720' if lo>0 else '#526477'
        lines.append(f'''<div class="data"><b>{label} <small>n={int(x['H'])+int(x['D'])}</small></b>
        <div class="track" style="color:{color}"><i style="left:{pct(lo):.5f}%;width:{pct(hi)-pct(lo):.5f}%"></i><em style="left:{pct(val):.5f}%"></em></div>
        <span style="color:{color}"><strong>{val:+.6f}</strong>　[{lo:+.6f}, {hi:+.6f}]</span></div>''')
    return f'''<section class="v{n}"><p>{desc}</p><div class="data head"><b>幅值组</b><div>← 评分改善　　　 0 　　　 评分变差 →</div><span>差值　[母图配对 95% 区间]</span></div>{''.join(lines)}</section>'''
def scale_row(method,title):
    q=[x for x in scales if x['condition']=='geo10' and x['method']==method and x['threshold']=='clean']
    assert len(q)==6
    vals=[int(next(x['alarms'] for x in q if x['scale']==s)) for s in ['S1','S2','S3','S4','S5','all']]
    return '<tr><th>'+title+'</th>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
tabs=''.join(f'<input type="radio" name="view" id="v{i}" '+('checked' if i==0 else '')+'>' for i in range(4))
labels=''.join(f'<label for="v{i}">{s[0]}</label>' for i,s in enumerate(views))
rules=''.join(f'#v{i}:checked ~ section.v{i}{{display:block}}#v{i}:checked ~ nav label[for="v{i}"]{{background:#183945;color:white}}#v{i}:focus-visible ~ nav label[for="v{i}"]{{outline:3px solid #e9ad4c}}' for i in range(4))
panels=''.join(view(*v) for v in views)
def rget(t):return next(x for x in refusal if x['condition']=='geo10' and x['band']==t)
q=rget('primary')
a=next(r for r in iv if r['tier']=='d80' and r['approach']=='hpd_first')
assert int(a['covered'])==int(a['valid'])==41 and int(q['top_hit'])==5 and int(q['old_top_hit'])==6
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T04-B｜校准复核</title><style>
*{box-sizing:border-box}body{margin:auto;padding:4.2vw 5vw 70px;max-width:1150px;background:#f5f5f0;color:#183945;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}h1{font-size:clamp(25px,3vw,40px);line-height:1.3;margin:12px 0}h2{font-size:22px;margin:0}small,.note{font-size:14px;color:#526477}header{margin-bottom:24px}main,article{background:white;padding:24px 28px;border:1px solid #d9dfda;border-radius:12px;margin:16px 0}nav{display:flex;gap:5px;flex-wrap:wrap;margin:18px 0}input{position:absolute;opacity:0;pointer-events:none}label{background:#e6eeeb;padding:7px 12px;border-radius:6px;cursor:pointer}section{display:none}.data{display:grid;grid-template-columns:100px minmax(250px,1fr) 300px;gap:12px;align-items:center;font-size:14px;border-bottom:1px solid #e6ebe9;padding:10px 0}.data small{font-size:11px;display:block;font-weight:400}.data span{text-align:right}.head{color:#647683;text-align:center;font-size:13px}.track{position:relative;height:30px;background:linear-gradient(90deg,#eff8f5 49.8%,#879a9a 49.8%,#879a9a 50.2%,#fff4ed 50.2%)}.track i,.track em{position:absolute;background:currentColor;top:13px;height:4px}.track em{top:9px;transform:translateX(-50%);width:12px;height:12px;border-radius:50%;box-shadow:0 0 0 2px white}
table{width:100%;border-collapse:collapse;margin:15px 0;text-align:center}th,td{padding:8px;border-bottom:1px solid #d9dfda}th:first-child{text-align:left}a{color:#036b64;text-underline-offset:4px}p{margin:12px 0}article p{font-size:15px}footer{font-size:14px}
@media(max-width:850px){main,article{padding:18px}.data{grid-template-columns:70px 1fr;font-size:13px;gap:4px}.data span{grid-column:1/3}.head span{display:none}.head div{font-size:11px}th,td{padding:4px;font-size:13px}}
'''+rules+'''</style>
<header><strong>T04-B　/　校准与阈值冻结　·　独审后复核</strong><h1>校准收益随样本构成而变化</h1>
30 张原开发母图　·　两载纯差分 A0　·　不补测　·　仅供探索</header>
<main><h2>全杆损伤事件的 Brier 差值</h2>'''+tabs+'<nav>'+labels+'</nav>'+panels+'''
<p class="note">每行都在同一批样本上算“映射后减物理概率”。点为差值，线为 2,000 次整图配对重抽区间。零线左侧较好，灰色区间包含零。各视图横轴固定为 −0.018 至 +0.018。不同视图的权重或假设有变化，不据此选型。</p>
<p class="note">主档含 10% 与 25%，强档含 50% 与 80%。六行共用同一批 360 个健康例。各单档 180 个损伤例，合档各 360 个。假设先验只用于敏感性检查。</p></main>
<article><h2>尺度修正后，误警移到了哪里？</h2>
<table><tr><th>健康误警数</th><th>S1</th><th>S2</th><th>S3</th><th>S4</th><th>S5</th><th>合计</th></tr>'''+scale_row('base','原分数')+scale_row('log15','固定系数 1.5')+'''</table>
<p>每档 6 张母图，各有 72 次判决。调整后消除 5 次误警，新增 4 次。主档有效前三只多一例，命中的是第二名。</p></article>
<article><h2>两项容易误读的改善</h2>
<p><b>拒答</b>　只在原名单概率质量过半时签发，主档错首选从 22 例降至 3 例，但 26 次报警中有 20 次不再签发，10% 档唯一正确首选也被拒绝。</p>
<p><b>区间</b>　80% 档连续闭合最高后验密度区间在正确首选中覆盖 41/41，计入漏报和错位后为 41/180。区间变化没有增加正确首选。</p>
</article><footer><a href="brier_sensitivity.csv">配对数据</a>　<a href="scale/health_scales.csv">误警分层</a>　<a href="refusal/summary.csv">拒答表</a>　<a href="interval/summary.csv">区间表</a>　<a href="../reliability/index.html">首评可靠性图</a></footer></html>'''
assert page.count('class="track"')==24 and page.count('<section')==4 and page.count('<label')==4
p=folder/'overview.html'
if p.exists():assert p.read_text(encoding='utf8')==page
else:p.write_bytes(page.encode())
now=datetime.datetime.now().astimezone()
log=folder/'logs'/now.strftime('%Y%m%d_%H%M%S_%f_view.json')
log.write_text(json.dumps(dict(time=now.isoformat(),files=inputs,rows=24,views=4,
    output=hashlib.sha256(p.read_bytes()).hexdigest(),seconds=time.perf_counter()-start),indent=2),encoding='utf8')
print('verified 4 views, 24 paired contrasts')
