"""Build an evaluation-only figure from frozen tables, no graph or model access."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties as Font
from matplotlib.ticker import PercentFormatter
A=Path(__file__).resolve().parent
D=A.parent
png=A/'response.png'
if len(sys.argv)==2:
    assert sys.argv[1].isidentifier()
    png=A/sys.argv[1]/'response.png'
if png.exists():raise FileExistsError(png)
m=pd.read_csv(D/'members.csv',float_precision='round_trip')
h=m[m.blind_U].copy()
e=pd.read_csv(D/'migration.csv').query("q==75").set_index('scenario')
fig=plt.figure(figsize=(12,5.9),facecolor='white')
blue='#205786';teal='#007565';dark='#162E40';accent='#BD501E';gray='#577084'
font=lambda size,b=False:Font(fname='C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size=size)
def text(x,y,msg,sz=11,color=dark,b=False):
    fig.text(x,y,msg,fontproperties=font(sz,b),color=color)
text(.045,.922,'相同的 99 根低信号端腹杆，换一组载荷会改变响应排名',17,dark,True)
text(.045,.865,'柱面 10 图  ·  10% 折减  ·  原两载全自由 XYZ 距离低于 2.48647  ·  高位取同图全部杆的 Q75 及以上',10,gray)
ax=fig.add_axes([.075,.205,.385,.54])
bx=fig.add_axes([.56,.205,.395,.54])
text(.045,.785,'五载合计与移出拟合载后的同图排名',12,dark,True)
text(.54,.785,'各口径下仍在高位的根数',12,dark,True)
for a in [ax,bx]:
    for spine in a.spines.values():spine.set_visible(False)
    a.tick_params(axis='both',colors=gray,labelsize=10,length=0,pad=5)
    a.set_axisbelow(True)
ax.set_xlim(0,1);ax.set_ylim(0,1)
t=np.arange(5)/4
ax.set_xticks(t);ax.set_yticks(t)
ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(color='#E0E8EB',linewidth=.7)
ax.axhspan(.75,1,color='#E7F5F0',zorder=0)
ax.axvline(.75,color=gray,ls='--',lw=1)
ax.axhline(.75,color=gray,ls='--',lw=1)
ax.scatter(h.rank_S5,h.rank_drop2,c=np.where(h.blind_S5,accent,np.where(h.blind_drop2,teal,blue)),
           s=26,alpha=.84,edgecolors='white',linewidths=.45,zorder=3)
ax.set_xlabel('五载合计的图内百分位',fontproperties=font(10),color=dark)
ax.set_ylabel('三种构造载合计的图内百分位',fontproperties=font(10),color=dark)
for g,j,pt in [(25,472,(.30,.91)),(33,3106,(.035,.60)),(26,226,(.24,.08))]:
    u=h[(h.g==g)&(h.member1==j)].iloc[0]
    ax.annotate('G%d-%d'%(g,j),xy=(u.rank_S5,u.rank_drop2),xytext=pt,color=dark,
         arrowprops=dict(arrowstyle='-',color=gray,lw=.85),fontproperties=font(9),
         bbox=dict(boxstyle='round,pad=0.18',fc='white',ec='none',alpha=.92))
names=['WY','AY','drop2','AX','S5','max5','fit2']
y=np.arange(len(names))[::-1]
values=e.loc[names,'stay'].values
bx.set_xlim(0,99);bx.set_xticks([0,25,50,75,99]);bx.set_ylim(-.6,6.6)
bx.set_yticks(y)
bx.set_yticklabels(['横向 +Y','Y 半跨','三构造载','X 半跨','五载合计','五载峰值','原两载'],fontproperties=font(10))
bx.barh(y,[99]*len(y),height=.54,color='#EDF2F5')
bx.barh(y,values,height=.54,color=[blue,blue,teal,blue,accent,accent,gray])
for x,yy in zip(values,y):
    bx.text(x+1.4,yy,str(x),color=dark,va='center',fontproperties=font(10,True))
bx.set_xlabel('根数（原 99 根内）',fontproperties=font(10),color=dark)
text(.046,.054,'左图每点对应一根杆。右图只数原名单的保留项。三构造载另有 11 根新进入，合计 47 根。合成载结果仅作情景比较。',10,gray)
fig.savefig(png,dpi=150)
