"""Offline join of paired trials with geometry; invoked only after scoring."""
import csv
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.ticker import PercentFormatter, LogFormatterMathtext
from distances import OUT, ROOT, SIZES, BANDS, RATES, NOISES, key, require, records, write

METHODS = ("A", "pick", "random", "repeat")
NREP = 4


def join(cells):
    paired = defaultdict(dict)
    with (ROOT / 'cases.csv').open('r', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            g, ns, method = (row[k] for k in ('graph', 'noise', 'method'))
            if (not row['member'] or ns not in NOISES or method not in METHODS
                    or int(row['points']) != SIZES[g][2]):
                continue
            k = key(row)
            require(row['role'] == cells[k]['role'], (k, 'role mismatch'))
            pair = k, row['rep']
            require(method not in paired[pair], (pair, method, 'duplicate'))
            paired[pair][method] = row
    # Check common simulation keys rather than treating repeated measurements
    # as additional bars. The trigger subset must use the same pre-action gate.
    den = Counter(k for k, rep in paired)
    require(set(den) == {k for k in cells if k[1] == SIZES[k[0]][2]}
            and set(den.values()) == {NREP}, 'incomplete paired sparse trials')
    for (k, rep), trial in paired.items():
        require(set(trial) == set(METHODS), (k, rep, 'missing arm'))
        require(len({int(v['trigger']) for v in trial.values()}) == 1, (k, rep, 'trigger'))
    return paired


def tally(cells, paired):
    strata = defaultdict(Counter)
    matrix = Counter()
    scores = defaultdict(Counter)
    for (k, rep), trial in paired.items():
        g, n, noise, member, d = k
        cell = cells[k]
        nearest = set(cell['nearest'].split('|'))
        trigger = int(trial['pick']['trigger'])
        origin, band = cell['original_band'], cell['band']
        for method in METHODS:
            r = trial[method]
            best = r['best']
            alarm, hit, top = [int(r[q]) for q in ('alarm','hit','top_hit')]
            require(hit == int(bool(alarm and best == member)) and 0 <= hit <= top <= alarm <= 1,
                    (k, rep, method, 'inconsistent decision'))
            guessed = best if alarm and best else ''
            wrong = int(bool(guessed and not hit))
            outcome = ('correct' if hit else 'wrong' if wrong else
                       'no_unique' if alarm else 'no_alarm')
            values = dict(cases=1, alarm=alarm, hit=hit, top_hit=top, wrong=wrong,
                          wrong_nearest=int(wrong and best in nearest),
                          no_unique=int(outcome=='no_unique'), no_alarm=1-alarm)
            scores[k,method].update(values)
            matrix[k,method,outcome,guessed] += 1
            for subset in (('all', 'triggered') if trigger else ('all',)):
                for fr in ('all', origin):
                    for to in ('all', band):
                        strata[g, n, noise, d, method, subset, fr, to].update(values)
    detailed, confusion, cross = [], [], []
    for (k, method), counts in sorted(scores.items()):
        c = cells[k]
        detailed.append(dict(**{name:c[name] for name in (
            'graph','points','noise','member','role','d','original_band','band',
            'D0','D1','nearest','nearest_d')}, method=method, **counts,
            hit_rate=counts['hit']/counts['cases'], top_rate=counts['top_hit']/counts['cases']))
    for (k, method, outcome, pred), count in sorted(matrix.items()):
        c = cells[k]
        confusion.append(dict(**{name:c[name] for name in (
            'graph','points','noise','member','role','d','original_band','band','nearest')},
            method=method, outcome=outcome, predicted=pred, cases=count,
            truth_total=scores[k, method]['cases'],
            nearest_wrong=int(outcome=='wrong' and pred in c['nearest'].split('|'))))
    for (g, n, ns, d, method, subset, fr, to), counts in sorted(strata.items()):
        require(counts['hit']+counts['wrong']+counts['no_unique']+counts['no_alarm']
                == counts['cases'], "paired confusion partition")
        cross.append(dict(graph=g, points=n, noise=ns, d=d, method=method,
                          subset=subset, original_band=fr, sparse_band=to, **counts,
                          hit_rate=counts['hit']/counts['cases'],
                          top_rate=counts['top_hit']/counts['cases']))
    require(sum(r['cases'] for r in confusion) == len(paired)*len(METHODS), "confusion count")
    write('paired_hits.csv', detailed)
    write('confusion.csv', confusion)
    write('migration_hits.csv', cross)
    return scores, len(confusion), len(cross)


def panel(cells, scores, graph, noise):
    bars, full, sparse = SIZES[graph]
    data = defaultdict(list)
    xs, ys = [], []
    for k, r in cells.items():
        g, n, ns, member, d = k
        if (g, ns) != (graph, noise):
            continue
        z = scores[k,'A']['top_hit']/NREP if n == sparse else 0
        x, y = float(r['D0']), float(r['D1'])
        data[n, d].append((x, y, z))
        xs.append(x)
        ys.append(y)
    # Show very small and zero distances at a common floor for the log axes.
    # Retain their unmodified values in the underlying table.
    floor = 1e-7
    clipped = sum(x < floor or y < floor for x, y in zip(xs, ys))
    xy_min = min(xs + ys)
    lo = 10**np.floor(np.log10(max(floor, xy_min))) / 1.35
    hi = max(3, max(xs)*1.65)
    step = 1 if hi/lo < 3e5 else 2
    powers = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi))+1)
    ticks = 10.**powers[powers % step == 0]
    dark = '#152e43'
    subdued = '#486073'
    cmap = mc.ListedColormap(['#b7c4d1','#3d82b5','#174477','#e28e25','#a6321d'])
    norm = mc.BoundaryNorm(np.linspace(-.125, 1.125, 6), cmap.N)
    fig, axes = plt.subplots(2, 4, figsize=(14,8.3))
    fig.subplots_adjust(left=.093, right=.974, top=.815, bottom=.20, wspace=.12, hspace=.17)
    title = "主噪声" if noise == "main" else "固定单次标准差 0.01 mm"
    fig.text(.028, .943, f"{graph}    健康距离与最近异杆距离", fontsize=18, color=dark)
    fig.text(.029, .902, f"{title}    /    {bars} 根杆    /    每档逐杆匹配同一折减率下的两载响应",
             fontsize=11, color=subdued)
    fig.text(.97, .94, 'C06   +   W+X', ha='right', fontsize=12, color=subdued)
    for j, rate in enumerate(RATES):
        for i, n in enumerate((full,sparse)):
            ax = axes[i,j]
            x, y, z = np.array(data[n,rate]).T
            require(len(z) == bars, "panel denominator")
            ax.set(xscale='log', yscale='log', xlim=(lo,hi), ylim=(lo,hi))
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_ticks(ticks)
                axis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.tick_params(which='major', colors=subdued, labelsize=8,
                           length=2, labelleft=not j, labelbottom=bool(i))
            ax.tick_params(which='minor', length=0)
            ax.grid(which='major', lw=.45, color='#e0e6eb')
            for s in ax.spines.values():
                s.set_color('#b4c0cb')
            ax.axhline(1., lw=.9, color='#586e82', ls='--')
            ax.axvline(1., lw=.9, color='#586e82', ls='--')
            ax.plot([lo,hi],[lo,hi], color='#8193a1', lw=.8)
            if i:
                order = np.argsort(z)
                dots = ax.scatter(np.maximum(x,floor)[order], np.maximum(y,floor)[order],
                                  c=z[order], cmap=cmap, norm=norm, s=14,
                                  linewidths=.15, edgecolors='white', zorder=5)
                subtitle = f'前三有效覆盖  {z.mean():.1%}'
            else:
                ax.set_title(f'{rate:.0%}', fontsize=12, color=dark, pad=9)
                ax.scatter(np.maximum(x,floor), np.maximum(y,floor), s=10, c='#48728e',
                           alpha=.70, linewidths=0, zorder=5)
                subtitle = rf'$D_1 > 1$   {np.count_nonzero(y > 1)} / {bars}'
            ax.text(.05,.92,subtitle, transform=ax.transAxes, color=dark, fontsize=9.3,
                    va='top', zorder=7, bbox=dict(facecolor='white', alpha=.87, edgecolor='none', pad=1))
            if j == 0:
                ax.set_ylabel(f'{n} 点' + '    ' + r'$D_1$', fontsize=11, color=dark)
    fig.text(.53,.133, r'到健康的距离  $D_0$', ha='center', color=dark, fontsize=11)
    fig.text(.03,.072, '下排颜色    /    补测前 A 的逐杆前三有效覆盖率', fontsize=10, color=dark)
    color_ax = fig.add_axes([.317, .074, .30, .016])
    color_bar = fig.colorbar(dots, cax=color_ax, orientation='horizontal',
                             ticks=np.linspace(0,1,5), format=PercentFormatter(1, decimals=0))
    color_bar.outline.set_visible(False)
    color_bar.ax.tick_params(colors=subdued, labelsize=9, length=1)
    fig.text(.97,.075, f'每杆 {NREP} 次含噪观测，漏报与拒答计未覆盖', ha='right',
             fontsize=10, color=dark)
    foot = '横纵轴均按双载差分标准差缩放。灰色斜线为等距线，虚线 1 仅用于分层。'
    if clipped:
        foot += f'有 {clipped} 点的距离低于 ' + r'$10^{-7}$，图中按该下限显示。'
    fig.text(.03,.022, foot, fontsize=9, color=subdued)
    stem = f"{graph}_{noise}"
    fig.savefig(OUT / (stem+'.png'), dpi=180)
    fig.savefig(OUT / (stem+'.pdf'), metadata={'Creator':'T02-B', 'CreationDate':None})
    plt.close(fig)
    return dict(graph=graph, noise=noise, states=len(xs), clipped=clipped)


def main():
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False, 'pdf.fonttype':42})
    cells = {key(r):r for r in records(OUT/'distances.csv')}
    require(len(cells) == 12288, "distance keys")
    paired = join(cells)
    scores, confusion_n, cross_n = tally(cells, paired)
    plots = [panel(cells, scores, g, ns) for g in SIZES for ns in NOISES]
    return dict(paired_trials=len(paired), arms=len(METHODS), confusion_n=confusion_n,
                cross_n=cross_n, plots=plots)
