"""Chinese, spreadsheet-friendly views. Existing full-precision tables remain the primary numerical sources."""
import csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
def one(tbl,**keys):
    found=[r for r in tbl if all(r[k]==str(v) for k,v in keys.items())]
    assert len(found)==1
    return found[0]
def pct(v):return round(100*float(v),5)
def num(v):return round(float(v),6)
def main():
    score=read(EVAL/'performance.csv');time=read(EVAL/'time_summary.csv');peak=read(EVAL/'peak_summary.csv')
    env=read(EVAL/'regret.csv');comp=read(EVAL/'comparison.csv');grad=read(GRAD/'gradient_summary.csv')
    cond=read(EVAL/'condition.csv');top=read(EVAL/'topology.csv')
    names={'FE':'稀疏有限元','B11':'B11-S','GNN':'纯数据图网络','V4':'四步基 V4','V64':'保矩基 V64','Learned':'学习修正基'}
    use={'FE':'本模型的参照计算。承载力另验','B11':'历史基线','GNN':'同族探索与安排复核','V4':'低阶方法对照','V64':'同族常规组合降阶对照','Learned':'研究风雪作用区移动。暂不推广至关键内力'}
    wide=[];cases=[]
    for a,name in names.items():
        z=one(comp,arm=a)
        c=one(score,arm=a,group='template',scope='all',seed='mean');h=one(score,arm=a,group='all50',scope='all',seed='mean')
        t=one(time,arm=a.lower(),scope='all')
        p=one(peak,arm=a,group='template') if a!='FE' else None
        b=one(cond,arm=a,condition='support',key='both') if a!='FE' else None
        g={'V4':'V4_new','V64':'V64_new','Learned':'Learned_new'}.get(a,a)
        template={
            '方法':name,'代码':a,'适用说明':use[a],'训练参数量':12352 if a=='B11' else (0 if z['params']=='-' else int(z['params'])),
            '常规_综合误差_pct':pct(c['E']),'常规_位移误差_pct':pct(c['u']),'常规_轴力误差_pct':pct(c['N']),
            '常规_反力误差_pct':pct(c['R']),'常规_联合达标数':int(c['hits']),'常规_总数':int(c['n']),
            '常规_达标率_pct':pct(float(c['hits'])/int(c['n'])),'筛选18座_内插误差_pct':pct(z['E_ID_inner']),'大图12座_内插误差_pct':pct(z['E_large_inner']),
            '开发30座_换系数误差_pct':pct(z['E_all_coeff']),'开发30座_内插误差_pct':pct(z['E_all_inner']),
            '开发30座_雪区增量误差_pct':pct(z['dS']),'开发30座_风区增量误差_pct':pct(z['dW']),
            '开发30座_斑块误差_pct':pct(z['E_all_patch']),'开发30座_点载误差_pct':pct(z['E_all_point']),
            '开发30座_50载误差_pct':pct(h['E']),'50载_联合达标数':int(h['hits']),'50载_总数':int(h['n']),
            '50载_联合达标率_pct':pct(float(h['hits'])/int(h['n'])),
            '新增支承9座_总量误差_pct':pct(b['E']) if b else '参照','新增支承9座_反力绝对差_kN':num(b['added_AE_kN']) if b else '参照',
            '箱形桁架12座_五载四类等权误差_pct':pct(one(top,arm=a,family='T',side='primary',band='all')['E']) if a=='GNN' else '参照' if a=='FE' else '未评' if a=='B11' else '不适用',
            '关键压杆低估_kN':num(c['B_kN']),'峰点命中率_pct':pct(p['hit']) if p else 100.,
            '峰点至并列集合最近距离_m':num(p['nearest_m']) if p else 0.,'峰值绝对误差_mm':num(p['mae_peak_mm']) if p else 0.}
        for s,label in [('T','拉'),('C','压')]:
            v=one(env,arm=a,scope='all',sign=s)
            for zh,k,fn in [('命中率_pct','hit',pct),('平均错选损失_kN','mean_L',num),('逐图P95均值_kN','p95_L',num),('全体最大损失_kN','max_L',num),('平均同组合偏差_kN','mean_bias',num),('平均同组合绝对偏差_kN','mae_bias',num)]:
                template[label+zh]=fn(v[k])
            if a!='FE':
                cases.append({'方法':name,'方向':label,'母结构':v['worst_tag'],'种子_0表示无训练':v['worst_seed'],'原杆号':v['worst_id'],
                 '真实控制':v['worst_fe_key'],'预测所选':v['worst_pred_key'],'真值极值_kN':num(v['worst_true_kN']),'所选组合真值_kN':num(v['worst_at_kN']),
                 '所选组合估计_kN':num(v['worst_pred_kN']),'错选损失L_kN':num(v['max_L']),'错选损失与真实极值比_pct':pct(v['worst_ratio']),
                 '反向截零后错选损失_kN':num(float(v['worst_true_kN'])-max(float(v['worst_at_kN']),0.)),
                 '所选组合偏差b_kN':num(v['worst_bias']),'代数包络偏差b减L_kN':num(v['worst_gap'])})
        for k,title in [('resN','直接轴力平衡残差比'),('resU','位移恢复平衡残差比'),('const','本构偏差'),('balance_R','反力恢复偏差')]:template[title]=float(c[k])
        template.update({'互等功偏差中位_pct':pct(z['eta_median']),'负功组数':z['neg_pairs'],'结构与种子配对数':z['n_pairs']})
        for m,title in [('M','固定力'),('G','同步自重')]:
            u=one(grad,arm=g,mode=m);template[title+'_9座梯度相对误差中位_pct']=pct(u['rel'])
            template[title+'_9座梯度余弦中位']=num(u['cosine'])
        template.update({'首次总耗时_ms':num(t['cold_ms']),'复用总耗时_ms':num(t['warm_ms']),'计时_达标数':t['hits'],'计时_总数':t['total']})
        assert len({q.lower() for q in template})==len(template)
        wide.append(template)
    table(EVAL/'正演方法对照总表.csv',wide);table(EVAL/'拉压错选极值杆件.csv',cases)
    print(len(wide),'methods',len(wide[0]),'fields',len(cases),'cases')
if __name__=='__main__':main()
