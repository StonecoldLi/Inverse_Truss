"""Paper-ready paired D0/D1 chart, using only the submitted and graded distances."""
from run import *
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm, ticker
from matplotlib.lines import Line2D

def main():
    data=read('distances.csv')
    assert len(data)==672
    cn=fm.FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc')
    bold=fm.FontProperties(fname=r'C:\Windows\Fonts\msyhbd.ttc')
    ink='#152f43';sub='#466071'
    colors={'upper_chord':'#047A78','lower_chord':'#C35521','web':'#315CAA'}
    markers={'upper_chord':'o','lower_chord':'^','web':'s'}
    fig=plt.figure(figsize=(13.4,7.9),facecolor='white')
    def text(x,y,s,size=10,b=False,color=ink,**kw):
        fig.text(x,y,s,fontproperties=bold if b else cn,fontsize=size,color=color,**kw)
    text(.065,.926,'健康距离与最近异杆距离',21,True)
    text(.065,.881,'单图全杆基准   /   C06 与 W+X   /   72 个自由竖向点   /   无噪声   /   每档 336 杆',11,False,sub)
    for i,(k,label) in enumerate(zip(colors,['上弦','下弦','腹杆'])):
        x=.707+i*.087
        fig.add_artist(Line2D([x],[.933],marker=markers[k],color=colors[k],ms=7,transform=fig.transFigure))
        text(x+.012,.925,label,10)
    panels=[]
    for side,(rate,focus) in enumerate([('0.1',[102,178,305]),('0.25',[102,174,305])]):
        rows=[r for r in data if r['d']==rate]
        x0=.072+.477*side
        ax=fig.add_axes([x0,.252,.414,.475]);panels.append(ax)
        text(x0,.799,['A    模量折减 10%','B    模量折减 25%'][side],14,True)
        line=['近健康 205   ·   近异杆 46   ·   两者均远 85','近健康 95   ·   近异杆 14   ·   两者均远 227'][side]
        n=[sum(r['band']==k for r in rows) for k in ('near_health','near_competitor','separated')]
        assert n==[[205,46,85],[95,14,227]][side]
        text(x0,.755,line,10,False,sub)
        ax.set(xscale='log',yscale='log',xlim=(.007,24),ylim=(.006,12))
        ticks=[.01,.1,1,10]
        ax.set_xticks(ticks);ax.set_yticks(ticks)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_formatter(ticker.FuncFormatter(lambda v,p:'%g'%v))
            axis.set_minor_locator(ticker.NullLocator())
        ax.axvspan(.007,1,color='#F6F3EE',lw=0)
        ax.fill_between([1,24],[.006,.006],[1,1],color='#EBF1F7',lw=0)
        ax.plot([.007,12],[.007,12],color='#82909A',lw=1,ls=(0,(4,4)))
        ax.grid(color='#D7E0E4',lw=.7,alpha=.8)
        ax.set_axisbelow(True)
        ax.axvline(1,color='#7F8F98',lw=.95);ax.axhline(1,color='#7F8F98',lw=.95)
        ax.tick_params(axis='both',colors=sub,labelsize=10,length=0,pad=6)
        for sp in ax.spines.values():sp.set_color('#D3DDE4')
        ax.set_xlabel(r'健康距离  $D_0$',fontproperties=cn,fontsize=11,color=ink,labelpad=6)
        ax.set_ylabel(r'最近异杆距离  $D_1$',fontproperties=cn,fontsize=11,color=ink,labelpad=4)
        for k in colors:
            g=[r for r in rows if r['role']==k]
            ax.scatter([float(r['D0']) for r in g],[float(r['D1']) for r in g],s=22,
                       c=colors[k],edgecolors='white',lw=.4,alpha=.78,marker=markers[k],zorder=4)
        for i,m in enumerate(focus):
            v=next(r for r in rows if int(r['member'])==m)
            x,y=float(v['D0']),float(v['D1'])
            ax.scatter([x],[y],s=75,facecolor='none',edgecolors=ink,lw=1.1,zorder=6)
            tx,ty=[(.016,.19),(2.25,.065),(.35,4.6)][i]
            ax.annotate(str(m)+' 号杆',(x,y),xytext=(tx,ty),fontproperties=bold,fontsize=9,color=ink,
               arrowprops=dict(arrowstyle='-',color=ink,shrinkB=5,lw=.75),
               bbox=dict(fc='white',alpha=.92,ec='none',pad=2.5),zorder=7)
    fig.add_artist(Line2D([.066,.963],[.145,.145],transform=fig.transFigure,color='#CBD6DD',lw=.9))
    text(.066,.100,'读图',10,True)
    text(.113,.100,'两轴均为对数尺度。米色区为 $D_0$ ≤ 1，蓝色区为 $D_0$ > 1 且 $D_1$ ≤ 1。斜虚线为 $D_1$ = $D_0$，标注为真杆号。',10,False,sub)
    text(.066,.058,'口径',10,True)
    text(.113,.058,'距离按每载差分标准差缩放。异杆可在 0 至 80% 内连续拟合。分区只描述距离，数值 1 未用于报警或判定并列。',10,False,sub)
    fig.savefig(D/'figures/distance.png',dpi=205)
    fig.savefig(D/'figures/preview.png',dpi=96)
    fig.savefig(D/'figures/distance.svg')
    fig.savefig(D/'figures/distance.pdf')
    plt.close(fig)
    return dict(n=len(data),source=stamp('distances.csv'),mpl=matplotlib.__version__)

