"""Vector charts for graph-paired results. This file is loaded by report.py."""
from html import escape
NA='#536879'
FG='#102d42'
TEAL='#057769'
BLUE='#225fb2'
AMBER='#a64d19'
LIGHT='#dbe4ea'
PAPER='#f4f7fa'
RED='#a43c31'
ALGS=['A0','Simple','P10']
class Canvas:
    def __init__(self,w,h):
        self.w=w;self.h=h
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" lang="zh-CN">',
          '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
        self.rect(0,0,w,h,PAPER)
    def rect(self,x,y,w,h,fill,r=0):
        self.parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" fill="{fill}" rx="{r}"/>')
    def text(self,x,y,txt,size=16,col=FG,anchor='start',bold=False):
        self.parts.append(f'<text x="{x:.3f}" y="{y:.3f}" fill="{col}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(txt))}</text>')
    def line(self,x1,y1,x2,y2,color=LIGHT,width=1,dash=False):
        pat='stroke-dasharray="5 4"' if dash else ''
        self.parts.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}" stroke-width="{width}" {pat}/>')
    def dot(self,x,y,r,color,open_=False,label=''):
        self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" stroke="{color}" stroke-width="2" fill="{"white" if open_ else color}"><title>{escape(label)}</title></circle>')
    def svg(self):
        return '\n'.join(self.parts+['</svg>\n'])

def legend(c,y,items):
    for x,label,color,open_ in items:
        c.line(x,y,x+31,y,color,2,open_)
        c.dot(x+15,y,4,color,open_)
        c.text(x+40,y+5,label,15,col=NA)

def range_max(values,floor):
    x=max(np.nanmax(values)*1.08,floor)
    return min(100.,np.ceil(x/4)*4)

def draw_curves(t):
    df=t[(t.condition.isin(CURVE))&(t.scope=='primary')]
    methods=[m for m in ALGS if len(df[df.method==m])==12]
    assert 'A0' in methods
    c=Canvas(1470,865)
    c.text(40,49,'测点比例与全例定位',30,bold=True)
    c.text(40,82,'30 张开发母图 · 两载 · 主噪声 · 10% 和 25% 折减等权',17,NA)
    legend(c,56,[(905,'几何最远点',TEAL,False),(1100,'固定随机',BLUE,True)])
    c.text(1280,61,'竖线为 95% 区间',15,NA)
    w=1390/len(methods)
    for col,m in enumerate(methods):
        left=40+col*w
        c.rect(left,110,w-15,635,'white',12)
        c.text(left+25,148,m,22,bold=True)
        for row,(field,lab,goal) in enumerate([('top_hit_rate','全例有效前三',80),('false_rate','健康误警',5)]):
            y=197+row*278;ph=187
            x=left+64;pw=w-119
            ymax=range_max(100*df[field+'_hi'].to_numpy(),8)
            c.text(left+25,y-15,lab+'（%）',16,bold=True)
            c.text(left+w-41,y-15,('目标 ≥ 80%' if row==0 else '目标 ≤ 5%'),14,RED,'end')
            ty=lambda v:y+ph*(1-v/ymax)
            for tick in np.linspace(0,ymax,5):
                c.line(x,ty(tick),x+pw,ty(tick))
                c.text(x-14,ty(tick)+5,f'{tick:g}',14,NA,'end')
            if ymax>=goal:c.line(x,ty(goal),x+pw,ty(goal),RED,1.4,True)
            for i,p in enumerate(PERCENT):c.text(x+pw*i/5,y+ph+25,str(p)+'%',14,NA,'middle')
            for j,(tag,color) in enumerate([('geo',TEAL),('rand',BLUE)]):
                table0=df[df.method==m].set_index('condition')
                previous=None
                for i,p in enumerate(PERCENT):
                    z=table0.loc[f'{tag}{p:02d}']
                    val,lo,hi=(float(z[k])*100 for k in [field,field+'_lo',field+'_hi'])
                    xx=x+pw*i/5+(-4 if not j else 4)
                    yy=ty(val)
                    if previous:c.line(*previous,xx,yy,color,2.3,bool(j))
                    previous=(xx,yy)
                    c.line(xx,ty(lo),xx,ty(hi),color,1.2)
                    for a in (lo,hi):c.line(xx-3,ty(a),xx+3,ty(a),color,1.2)
                    c.dot(xx,yy,4,color,bool(j),f'{tag}{p:02d} {m}  {val:.2f}%  [{lo:.2f}, {hi:.2f}]')
            if row==1:c.text(x+pw/2,y+ph+55,'名义测点比例',14,NA,'middle')
    c.text(40,784,'各方法每档均含 360 个健康、360 个主档损伤案例。两类布局按前缀嵌套，点数向上取整。各点按分折健康分数定阈。',16,NA)
    c.text(40,815,'区间按母图成对重抽 2,000 次。相邻名义比例等距排布，竖线略微错开。纵轴按行缩放，超出纵轴的目标仅用文字标注。',16,NA)
    c.text(1427,845,'T04-A   /   曲线',14,NA,'end')
    emit('curves.svg',c.svg())
def draw_budget(t):
    df=t[(t.condition.isin(BUDGET))&(t.scope=='primary')]
    methods=[m for m in ALGS if len(df[df.method==m])==4]
    assert 'A0' in methods
    colors=[TEAL,BLUE,AMBER]
    c=Canvas(1390,807)
    c.text(40,53,'相同的 12 个当前标量，怎样分配？',29,bold=True)
    c.text(40,86,'主噪声 · 每种安排分别用 360 个健康、360 个损伤案例评价',17,NA)
    legend(c,61,[(940+130*j,m,colors[j],False) for j,m in enumerate(methods)])
    c.rect(35,120,1320,571,'white',12)
    c.text(63,158,'观测安排',18,bold=True)
    labels=['12 点单载','6 点双载','6 点复测 · 共享基线','6 点复测 · 独立基线']
    for i,k in enumerate(BUDGET):
        y=198+121*i
        r=df[df.condition==k].iloc[0]
        c.text(63,y+30,labels[i],18,bold=True)
        c.text(63,y+63,f'当前 {r.current_mean:g}   健康 {r.health_mean:g}   测点 {r.points_mean:g}',15,NA)
        c.line(60,y-11,1330,y-11)
    for col,(k,label) in enumerate([('top_hit_rate','全例有效前三（%）'),('false_rate','健康误警（%）')]):
        x=358+500*col
        xmax=range_max(100*df[k+'_hi'].to_numpy(),8)
        width=343
        xx=lambda value:x+width*value/xmax
        c.text(x,158,label,18,bold=True)
        c.text(x+width+96,158,'案例数',15,NA,'end')
        for p in np.linspace(0,xmax,5):
            c.line(xx(p),191,xx(p),658)
            c.text(xx(p),678,f'{p:g}',14,NA,'middle')
        goal=80 if col==0 else 5
        if xmax>=goal:c.line(xx(goal),191,xx(goal),658,RED,1.2,True)
        for i,name in enumerate(BUDGET):
            for j,m in enumerate(methods):
                v=df[(df.method==m)&(df.condition==name)].iloc[0]
                v0,lo,hi=(v[s]*100 for s in (k,k+'_lo',k+'_hi'))
                y=236+121*i+27*(j-(len(methods)-1)/2)
                color=colors[j]
                c.line(xx(lo),y,xx(hi),y,color,1.8)
                for p in (lo,hi):c.line(xx(p),y-4,xx(p),y+4,color,1.4)
                c.dot(xx(v0),y,4,color,label=f'{m} {v0:.2f}% [{lo:.2f}, {hi:.2f}]')
                n=v.top_hit if col==0 else v.false_alarm
                c.text(x+width+96,y+5,f'{n}/360',15,color,'end',True)
    c.text(40,733,'横线为母图配对重抽 2,000 次得到的 95% 区间。红虚线指 5% 误警目标。有效前三目标为 80%。',16,NA)
    c.text(40,765,'健康读数计入同载参考。共享基线时，同点两次差分之间相关，观测和模板均用同一协方差白化。',16,NA)
    c.text(1345,781,'T04-A   /   预算',14,NA,'end')
    emit('budget.svg',c.svg())

def draw_reliability(t,bins):
    if not len(bins):return
    temp=[]
    for (cond,m,scope),g in bins.groupby(SKEY):
        k=f'{cond} / {m} / {scope}'
        b=t[(t.condition==cond)&(t.method==m)&(t.scope==scope)].brier.item()
        c=Canvas(1060,634)
        c.text(36,48,k,23,bold=True)
        c.text(36,80,f'健康与单杆损伤各 360 例    Brier  {b:.5f}',16,NA)
        c.rect(30,100,1000,502,'white',8)
        x0,y0,w=119,141,378
        for i in range(6):
            x=x0+i/5*w;y=y0+(5-i)/5*w
            c.line(x,y0,x,y0+w);c.line(x0,y,x0+w,y)
            c.text(x,y0+w+24,f'{i/5:g}',14,NA,'middle')
            c.text(x0-16,y+5,f'{i/5:g}',14,NA,'end')
        c.line(x0,y0+w,x0+w,y0,NA,1.6,True)
        c.text(74,129,'实际有损比例',14,NA)
        c.text(x0+w/2,579,'箱内平均预测概率',15,NA,'middle')
        xs=[590,720,827,950]
        for x,label in zip(xs,['概率箱','例数','均值','实际有损']):
            c.text(x,151,label,15,FG,'middle',True)
        for r in g.itertuples():
            y=189+37*r.bin
            c.line(547,y+11,1007,y+11)
            labels=[f'{r.lower:.1f}–{r.upper:.1f}',str(r.n)]
            if r.n:
                labels.extend([f'{r.mean_p:.3f}',f'{r.fraction:.3f}'])
                c.dot(x0+w*r.mean_p,y0+w*(1-r.fraction),3+np.sqrt(r.n)*.35,TEAL,label=f'n = {r.n}')
            else:labels.extend(['—','—'])
            for x,txt in zip(xs,labels):c.text(x,y,txt,15,FG,'middle')
        c.text(547,569,'左闭右开，末箱含 1。点大小表示样本量。',14,NA)
        if cond=='geo10' and m=='A0' and scope=='primary':emit('reliability.svg',c.svg())
        temp.append((k,c.svg()))
    temp.sort(key=lambda r:((r[0]!='geo10 / A0 / primary'),r[0]))
    # Static mark-up with native details for all supported conditions.
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>T04-A · 单杆概率可靠性</title><style>
    body{margin:28px auto;padding:0 16px;background:#f4f7fa;color:#102d42;font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1060px}
    summary{cursor:pointer;font-weight:600;padding:10px 15px}details{background:white;margin:9px 0;border-radius:8px}
    svg{max-width:100%;height:auto;display:block}</style>
    <h1>单杆概率可靠性</h1><p>仅列完整提供全杆损伤概率的条件。主档与强档共用健康例，不能累加样本量。虚线表示概率与观测比例一致。稀疏或空箱不足以确认已校准。</p>'''
    for j,(k,svg) in enumerate(temp):
        page+='<details'+(' open' if j==0 else '')+'><summary>'+escape(k)+'</summary>'+svg+'</details>'
    emit('reliability.html',page+'</html>')
def draw(t,bins):
    draw_curves(t)
    draw_budget(t)
    draw_reliability(t,bins)
