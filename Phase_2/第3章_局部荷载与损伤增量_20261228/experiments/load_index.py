"""Reusing the I inputs to test the O coefficients. Summary with physical units."""
from pathlib import Path
import argparse,csv
def make(root,out):
    def inputs(n):
        p=root/'results/pressure_link'/(n+'.csv')
        with p.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
    f=inputs('fields')
    index={(v['arm'],v['kind'],v['step']):v for v in f}
    r=[v for v in inputs('stations') if v['mode']=='all']
    types=dict(point='单节点',pair='反向两点',patch='相邻八点',scattered='分散三十二点',combined='合并一百二十八载')
    label=dict(standard='常规系数',old_avg_convex='原有界拟合',mix_avg_convex='只替换训练载',mix_bar_direct='三项同时改变')
    assert len(index)==40 and len(r)==len({(v['arm'],v['kind']) for v in r})==20
    title=['方法','系数名','局部力','全场载荷数','一次全场达标','一次综合误差均值_%','一次压力低估均值_N','一次压力高估均值_N',
      '一次包络错选','一次最大错选损失_N','二次全场达标','二次综合误差均值_%','二次压力低估均值_N','二次包络错选','二次最大错选损失_N',
      '二次测点配对数','完好绝对差通过','受损绝对差通过','增量绝对差通过','增量相对差通过','非微弱导数列','导数相对差通过',
      '受损最大绝对差上界_μm','增量最大绝对差上界_μm','增量相对差上界最大_%','非微弱导数相对差上界最大_%','来源']
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'27_局部训练与四杆折减的迁移核查.csv'
    with dest.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(title)
        for x in r:
            a,b=[index[x['arm'],x['kind'],s] for s in ['1','2']]
            pct=lambda v:100.*float(v)
            q=[label[x['arm']],x['arm'],types[x['kind']],a['n'],a['hits'],pct(a['E']),a['under_N'],a['over_N'],a['wrong'],a['peak_loss_N'],
                b['hits'],pct(b['E']),b['under_N'],b['wrong'],b['peak_loss_N'],x['n'],x['before'],x['after'],x['delta'],x['rel'],
                x['Jactive'],x['Jpass'],float(x['max_after_high_m'])*1.e6,float(x['max_delta_high_m'])*1.e6,
                pct(x['max_rel_high']),pct(x['max_Jrel_high']),'results/pressure_link/fields.csv 与 stations.csv']
            assert len(q)==len(title)
            w.writerow(q)
    print(dest.name,len(r))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',default=Path(__file__).resolve().parents[1],type=Path)
    cli.add_argument('--out',type=Path,required=True)
    a=cli.parse_args()
    make(a.root,a.out)

