"""Chinese summary and traceable rows for two known single-member states."""
from navigation import read,save
from pathlib import Path
import csv,argparse

METHODS=dict(tangent='完好点一阶',total='重装总量相减',update='有限元影响列增量相减',
             trained1='有界一次',trained2='有界两次',trained4='有界四次',
             at_a='在状态甲处求导',direct_gap='同杆差值公式')
OBS={'vertical8':'8 个竖向','xyz35':'35% 三向'}
KIND={'position':'同折减率换杆','degree':'同杆增加 0.01 个百分点'}
SCOPE={'all':'合并','truss':'桁架','grid':'网架'}
DEC={'1':'通过','-1':'超限','0':'未决','':'微弱'}
SEP={'1':'满足','-1':'不满足','0':'未决'}
def one(t):
    return dict(结构组=SCOPE[t['sample']],测点=OBS[t['output']],比较=KIND[t['kind']],甲的折减率_小数=(
      '0.10' if t['kind']=='degree' else '各档合计' if t['dA']=='all' else t['dA']),
      方法=METHODS[t['arm']],座数=t['structures'],对数=t['n'],非微弱差值=t['active'],不超过示例标准差=t['noise_below'],
      二范数中位数_微米=t['median_gap_um'],分量绝对差通过=t['absolute'],非微弱相对差通过=t['relative'],
      最大分量误差上界_微米=t['max_um'],最大相对差上界_比值=t['max_rel'],保守条件满足=t['separate'],
      差值相对达标但保守条件不满足=t['gap_ok_separate_fail'],两个增量均相对达标而差值超限=t['both_but_gap_fail'],
      高于示例标准差=t['noise_above'],其中满足保守条件=t['above_separate'],非微弱中未决=t['rel_open'],
      来源='pair_contrast/summary.csv')
def details(t):
    r=dict(结构=t['g'],测点=OBS[t['output']],比较=KIND[t['kind']],甲杆=t['memberA'],乙杆=t['memberB'],
           甲折减率_小数=t['dA'],乙折减率_小数=t['dB'],读数差范数下界_微米=t['norm_lo_um'],读数差范数上界_微米=t['norm_hi_um'],
           相对检查={'1':'非微弱','-1':'微弱','0':'未决'}[t['active']],
           与示例标准差比较={'1':'不超过','-1':'较大','0':'未决'}[t['below_noise']])
    for k in ['total','update','trained1','trained2','trained4','tangent','at_a','direct_gap']:
        name=METHODS[k]
        r[name+'相对差上界_比值']=t.get(k+'_rel','')
        r[name+'相对检查']=DEC[t[k+'_relative']] if t.get(k+'_absolute','') else ''
        if k in ['trained1','trained2','trained4','update']:
            r[name+'最大分量误差上界_微米']=t[k+'_max_um']
            r[name+'两状态最大误差范数上界的两倍_微米']=t[k+'_separate_cost_um']
            r[name+'保守条件']=SEP[t[k+'_separate']]
    return r
def run(out):
    save(out,'24_给定两个单杆状态的读数差',[one(t) for t in read('pair_contrast/summary')])
    target=out/'25_两状态差值与各自精度逐对检查.csv'
    n=0
    with target.open('w',encoding='utf-8-sig',newline='') as fp:
        for model in read('pair_contrast/structures'):
            for t in read('pair_contrast/pairs/'+model['g']):
                row=details(t)
                if not n:
                    w=csv.DictWriter(fp,list(row));w.writeheader()
                w.writerow(row);n+=1
    print(target.name,n,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)

