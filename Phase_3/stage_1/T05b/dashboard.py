"""Render the T05b full-amplitude numerical sample on one offline, printable page."""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
exec((HERE/'auxiliary.py').read_bytes())
start_audit('dashboard',HERE,['results.csv','paired.csv','confusion.csv','stratified.csv','reliability.csv'],['dashboard.html'])


def read(name):
    with (HERE / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def index(name, *keys):
    rows = read(name)
    out = {tuple(x[k] for k in ('layout', 'method') + keys): x for x in rows}
    assert len(out) == len(rows)
    return out


layouts = ('8', '72')
methods = {'node': '仅节点', 'fixed_V': '固定补测', 'guide_V': '引导补测'}
scores = index('results')
pairs = index('paired', 'baseline', 'event')
cm = index('confusion', 'actual')
groups = index('stratified', 'facet', 'level')
bins = index('reliability', 'bin')


def table(headers, body):
    return ('<table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers) +
            '</tr></thead><tbody>' + ''.join(body) + '</tbody></table>')


def row(*values, style=''):
    return f'<tr class="{style}">' + ''.join(f'<td>{v}</td>' for v in values) + '</tr>'


def main_table():
    body = []
    for l in layouts:
        for m, label in methods.items():
            a = scores[l, m]
            assert (a['healthy'], a['targets']) == ('336', '1008')
            assert int(a['hit3']) <= int(a['damaged_alarm'])
            assert int(a['local_max']) <= 456
            body.append(row(f'{l} 点', label, f"{a['false_alarm']} <small>{float(a['FPR']):.1%}</small>",
                            a['damaged_alarm'], f"{float(a['post_alarm_top3']):.2%}", a['screened'],
                            f"<b>{a['hit3']}</b> <small>{float(a['top3']):.1%}</small>",
                            a['hit1'], a['joint3'], a['loc_reject'], a['mech_reject'],
                            f"{float(a['macro_f1']):.3f}", style=m))
    return table('布局 方法 误警 报警 报警后前三 初筛 有效前三 首选 联合 位置拒答 机制拒答 宏F1'.split(), body)


def gains():
    body = []
    for l in layouts:
        for m, label in list(methods.items())[1:]:
            x = pairs[l, m, 'node', 'hit3']
            y = pairs[l, m, 'node', 'false_alarm']
            a = scores[l, m]
            assert int(x['net']) == int(a['hit3']) - int(scores[l, 'node']['hit3'])
            body.append(row(l + ' 点', label[:2], x['gained'], x['lost'], f"{int(x['net']):+d}",
                            f"{int(y['net']):+d}", f"{float(a['local_avg']):.1f}", style=m))
    return table('布局 补测 新增 丢失 净增 误警Δ 读数+'.split(), body)


def subsets():
    body = []
    for facet, level, title in [('mech', 'M', '仅降刚度'), ('mech', 'B', '仅初弯'),
                                ('mech', 'BM', '并存'), ('weak', '1', '弱力')]:
        a = [groups[l, 'guide_V', facet, level] for l in layouts]
        assert a[0]['targets'] == a[1]['targets']
        body.append(row(title, a[0]['targets'], a[0]['hit3'], a[1]['hit3']))
    return table(['目标组', '例数', '8 点', '72 点'], body)


def matrix(l):
    labels = ('H', 'M', 'B', 'BM')
    body = []
    for k in labels:
        s = cm[l, 'guide_V', k]
        cells = []
        assert sum(int(s[h]) for h in labels + ('R',)) == int(s['n']) == 336
        for h in labels + ('R',):
            a = int(s[h])
            opacity = .05 + .80 * math.sqrt(a / 336) if a else 0.
            color = '10,106,100' if k == h else '173,72,31'
            ink = 'white' if opacity > .63 else '#112b37'
            cells.append(f'<td style="background:rgba({color},{opacity:.3f});color:{ink}">{a}</td>')
        body.append(f'<tr><td>{k}</td>{"".join(cells)}</tr>')
    return '<section><h3>' + l + ' 点 · 引导补测</h3>' + table(('真＼判',) + labels + ('R',), body) + '</section>'


def reliability(l):
    b = [bins[l, 'node', str(i)] for i in range(10)]
    assert sum(int(v['n']) for v in b) == 1344
    art = [f'<svg viewBox="0 0 330 146" role="img" aria-label="{l}点节点损伤概率可靠性图">',
           '<path d="M26 8V108H318 M26 58H318 M26 8H318" fill="none" stroke="#d8e1e3"/>',
           '<path d="M26 108L318 8" stroke="#758994" stroke-dasharray="4 3"/>']
    for y, t in [(12, '1'), (62, '0.5'), (111, '0'), (126, 'p'), (141, 'n')]:
        art.append(f'<text x="12" y="{y}">{t}</text>')
    for i, a in enumerate(b):
        x = 26 + 29.2 * i
        art.append(f'<text x="{x:.1f}" y="126">{i/10:g}</text>')
        art.append(f'<text x="{x+14.6:.1f}" y="141" fill="#00655f">{a["n"]}</text>')
        if i:
            art.append(f'<path d="M{x:.1f} 8V108" stroke="#d8e1e3" stroke-width=".5"/>')
        if int(a['n']):
            p, f = float(a['mean_p']), float(a['empirical'])
            assert 0 <= p <= 1 and 0 <= f <= 1
            art.append(f'<circle cx="{26+292*p:.2f}" cy="{108-100*f:.2f}" r="3.6" fill="#00796c">'
                       f'<title>均值 {p:.3f}，实占 {f:.3f}，{a["n"]} 例</title></circle>')
    art.append('<text x="318" y="126">1</text></svg>')
    return f'<section><h3>{l} 点 · Brier {float(scores[l,"node"]["brier"]):.4f}</h3>{"".join(art)}</section>'


html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T05b　未知弯杆定位｜逐例配对</title>
<style>
*{{box-sizing:border-box;print-color-adjust:exact;-webkit-print-color-adjust:exact}}
body{{margin:0;background:#edf2f2;color:#102d39;font:14px/1.45 'Microsoft YaHei','Noto Sans CJK SC',sans-serif;font-variant-numeric:tabular-nums}}
main{{background:white;max-width:960px;margin:18px auto;padding:30px 36px}}
header{{border-top:5px solid #0b6d63;padding-top:10px;display:flex;align-items:center;justify-content:space-between}}
h1{{font-size:2em;letter-spacing:.03em;margin:0}}h2{{font-size:1.16em;margin:1em 0 .4em;border-top:1px solid #bacccd;padding-top:.55em}}
h3{{margin:0 0 .25em;font-size:1em}}b,header span{{color:#00675d}}header span{{font-weight:bold;letter-spacing:.06em}}
p{{margin:.4em 0;color:#425c65;font-size:.93em}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:2em}}.split{{grid-template-columns:1.42fr 1fr}}
table{{border-collapse:collapse;width:100%;font-size:.95em;text-align:right;white-space:nowrap}}
th,td{{padding:.36em .45em;border-bottom:1px solid #dce7e7}}
th{{font-weight:500;background:#173a49;color:white}}
th:first-child,td:first-child{{text-align:left}}.guide_V{{background:#e3f5ef}}
small{{font-size:.88em;color:#425c65}}svg{{display:block;width:100%;font:11px Arial,sans-serif;text-anchor:middle}}
footer{{margin-top:.9em;padding-top:.7em;border-top:2px solid #0b6d63;color:#425c65;font-size:.9em}}
a{{color:#05665f;margin-right:1em}}.wrap{{overflow:auto}}section{{min-width:0}}
@media screen and (max-width:780px){{main{{padding:16px;margin:0}}.grid{{grid-template-columns:1fr;gap:1em}}header{{display:block}}}}
@page{{size:A4 portrait;margin:10mm}}
@media print{{body{{background:white;font-size:9pt}}main{{margin:0;padding:0}}th,td{{padding:.23em .34em}}.wrap{{overflow:visible}}nav{{display:none}}}}
</style>
<main><header><h1>未知弯杆定位</h1><span>T05b　/　dev_C2_S1_01</span></header>
<p>独审后修订 · 1 张开发图 · 全 336 杆搜索 · C06 与 W+X · 8 点为主，72 点对照。候选全部排除时保留报警，位置与机制拒答。</p>
<h2>01　健康误警与全目标定位</h2>
<div class="wrap">{main_table()}</div>
<p>误警分母为 336 次健康试验。报警、初筛、有效前三、唯一首选和联合命中的分母均为 1,008 个目标。
报警后前三仅以已报警目标为分母。初筛计报警前名单含真杆，限制引导补测的命中上限。有效前三须报警且含真杆，联合另需机制正确。拒答统计全部 1,344 例。</p>
<div class="grid split">
<section><h2>02　逐例对照仅节点方案</h2>{gains()}
<p>新增、丢失、净增均指有效前三。误警Δ 计次数变化，读数+ 为每例平均新增标量数。两种方案每例最多补测 3 杆。</p></section>
<section><h2>03　引导补测的分组命中数</h2>{subsets()}
<p>弱力指至少一载的实际轴力绝对值低于 1 kN。该组与前三组重叠。</p></section></div>
<h2>04　引导补测后的机制混淆</h2>
<div class="grid">{''.join(map(matrix,layouts))}</div>
<p>行是真实机制，列为判定。H 健康，M 仅降刚度，B 仅初弯，BM 并存，R 拒答。每行 336 例。四类 F1 等权，拒答计漏失。此处只评机制。</p>
<h2>05　仅节点的损伤概率与实际占比</h2>
<div class="grid">{''.join(map(reliability,layouts))}</div>
<p>横轴为预测损伤概率，纵轴为该组实际损伤占比。点取组内均值，虚线表示两者相等。每 0.1 一组，n 为组内例数，空组不画点。</p>
<footer>固定和引导均用 V+Y。每杆共零 10 轮，轮间相关 0.10，四片应变联合端距及在载中点双轴位置，共 152 个标量。结果限于单图数值试验，无法据此证明跨结构误警水平或永久变形。
<nav><a href="results.csv">全部方法</a><a href="paired.csv">配对明细</a><a href="confusion.csv">混淆矩阵</a><a href="reliability.csv">概率分组</a><a href="stratified.csv">分层结果</a></nav>
</footer></main></html>
"""
out = HERE / 'dashboard.html'
payload = html.encode('utf-8')
if out.exists():
    if out.read_bytes() != payload:
        raise RuntimeError('Existing dashboard differs from the current score tables')
else:
    with out.open('xb') as f:
        f.write(payload)
print('dashboard', len(payload), 'bytes')
