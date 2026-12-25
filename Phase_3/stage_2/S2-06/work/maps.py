"""Draw aligned evidence panels using only the locally recomputed cells."""
import csv,hashlib
from pathlib import Path
from html import escape
R=Path(__file__).resolve().parent
src=R/'cells.csv'
with src.open(encoding='utf-8-sig') as f: cells={(r['cfg'],r['part']):r for r in csv.DictReader(f)}
config=['main10_geo','main10_z','main10_axis','main10_pool','main10_xyz','main10_z_rep3','main10_z3','fixed10_xyz','fixed10_z_rep3','fixed10_z3','main100_xyz','main100_z3']
desc=['几何 Z','增益 Z','原站选向','全池选向','三向','重复 Z','异站 Z','三向','重复 Z','异站 Z','三向','异站 Z']
row=[('all','全体')]+[(f+'|'+r,l+' · '+t) for f,l in [('C1','柱面'),('C2','球面'),('F1','平板')] for r,t in [('upper_chord','上弦'),('lower_chord','下弦'),('web','腹杆')]]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for field,fn,title in [('top_rate','observed','抽样实证　全例有效前三命中率'),('upper','bounds','同一抽样总体　有效前三概率上界')]:
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="964" viewBox="0 0 1440 964" role="img">','<title>'+title+'</title>',
       '<rect width="1440" height="964" fill="#ffffff"/>','<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,a,n=18,fill='#162d46',anchor='middle',wt=400):
        s.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{n}" font-weight="{wt}" text-anchor="{anchor}">{escape(str(a))}</text>')
    def box(x,y,w,h,c):s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    text(34,52,title,32,anchor='start',wt=700)
    text(1396,48,'C06、W+X　｜　单杆折减 10% 与 25%　｜　单位 %',18,anchor='end')
    text(34,91,('每个结构族和杆类组合含 10 张图、20 个杆位、40 个状态。失报、拒答和失败均保留。' if fn=='observed' else '每格按组内图等权、杆位等权、两档等权求界。组内平均健康误警 ≤5%，每次至多报 3 根。'),19,anchor='start')
    for a,b,label in [(0,4,'10% 站　逐向误差　4p'),(4,7,'10% 站　逐向误差　12p'),(7,10,'10% 站　0.01 mm　12p'),(10,12,'全站　逐向误差')]:
        x=164+a*103;w=(b-a)*103-3;box(x,123,w,41,'#18344f');text(x+w/2,150,label,18,'white')
    for j,c in enumerate(config):text(214+j*103,197,desc[j],17,wt=600)
    for i,(key,label) in enumerate(row):
        y=211+51*i+(i>0)*6+(i>=4)*7+(i>=7)*7
        text(33,y+31,label,18,anchor='start',wt=600)
        for j,c in enumerate(config):
            x=164+j*103;d=cells[c,key]
            if not d[field]:
                box(x,y,100,48,'#e7ebed');text(x+50,y+31,'—',20);continue
            v=float(d[field]);bg=[round((1-v)*a+v*b) for a,b in zip([242,248,251],[5,74,97])]
            box(x,y,100,48,'#%02x%02x%02x'%tuple(bg));text(x+50,y+31,f'{v*100:.1f}',20,'white' if v>.57 else '#102b3e',wt=600)
            if fn=='bounds' and v>=.8:box(x,y,100,4,'#ecaf3b')
    for i in range(101):
        v=i/100;box(164+4*i,775,4,11,'#%02x%02x%02x'%tuple(round((1-v)*a+v*b) for a,b in zip([242,248,251],[5,74,97])))
    for i in [0,25,50,75,100]:text(164+i*4,810,str(i),16)
    text(642,792,'—　自由竖向测站不足，未测',17,anchor='start')
    if fn=='bounds':box(1030,780,25,5,'#ecaf3b');text(1066,792,'上界未排除 80% 目标',17,anchor='start')
    text(34,853,'p 为每图自由 Z 数乘测点率后向上取整。原站选向固定测站，全池选向允许换站。异站 Z 使用 3p 个不同测站。',18,anchor='start')
    text(34,887,'重复 Z 采用三套独立健康帧与当前帧。三向测量在同一组 p 个站获取 XYZ。全站按全部自由 Z 站计。',18,anchor='start')
    text(34,924,('图中为一次开发试验。区间及对应健康误警见 cells.csv。不同配置共享母图，不能用配置数扩大样本量。' if fn=='observed' else '上界允许两档各自选择有利事件。数值超过 80% 只表示此界不能排除目标，不证明目标能够实现。'),18,anchor='start',wt=600)
    (R/(fn+'.svg')).write_text('\n'.join(s+['</g></svg>']),encoding='utf-8')
(R/'maps.sha256').write_text('\n'.join(sha(R/k)+'  '+k for k in ['cells.csv','maps.py','observed.svg','bounds.svg']),encoding='ascii')
