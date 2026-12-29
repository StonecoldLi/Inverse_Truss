"""Chinese summary of the fixed-budget pressure experiment. Standard library only."""
from pathlib import Path
import csv,argparse
def export(src,out):
    out.mkdir(parents=True,exist_ok=True)
    src=src/'results/pressure_stats/summary.csv'
    dest=out/'26_训练荷载及关键压杆的配对比较.csv'
    with src.open(encoding='utf-8-sig',newline='') as fp:
        rows=list(csv.DictReader(fp))
    assert len(rows)==216 and len({tuple(r[k] for k in ('sample','dataset','arm','step')) for r in rows})==216
    label={'standard':'常规系数','old':'原12载','mix':'替换4载','avg':'三通道','bar':'兼顾关键压杆','convex':'非负混合','direct':'直接限界'}
    sizes={'all':'全部','ID':'开发选型','large':'较大尺度'}
    groups={'prior4':'既有4载','extra12':'新增12载','local':'局部及复杂16载','regular':'常规30组合'}
    keys=['样本组','验证荷载','修正次数','方法代码','训练荷载','目标','误差约束','网架数','达标数','工况数',
       '综合误差均值_%','综合误差最大_%','位移均值_%','轴力均值_%','反力均值_%','平均低估_N','平均高估_N','压力平均绝对差_N',
       '最大低估_N','最大低估结构','工况','杆号','拉向错选数','压向错选数','拉向最大损失_N','压向最大损失_N',
       '逐座平均错选损失_N','来源']
    with dest.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(keys)
        for r in rows:
            a=r['arm']
            parts=['无','无','常规系数'] if a=='standard' else [label[v] for v in a.split('_')]
            line=[sizes[r['sample']],groups[r['dataset']],r['step'],a,*parts,r['grids'],r['ok'],r['n'],
                  *[100*float(r[v]) for v in ('E','max_E','u','N','R')],
                  *[r[j] for j in ('under_N','over_N','mae_N','peak_under_N','worst','where','member',
                                       'T_wrong','C_wrong','T_maxloss_N','C_maxloss_N','avg_loss_N')],'results/pressure_stats/summary.csv']
            assert len(line)==len(keys)
            w.writerow(line)
    print(dest.name,len(rows))
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    c.add_argument('--out',type=Path,required=True)
    a=c.parse_args()
    export(a.root,a.out)

