"""Plot the recorded paired development results; no validation choices here."""
from ops import *
os.environ.setdefault("MPLCONFIGDIR",str(Path(os.environ.get("TEMP","."))/"mpl_astra03"))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
font=FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
mpl.rcParams.update({"font.family":font,"axes.unicode_minus":False,"font.size":11,"text.color":"#163046",
                "axes.labelcolor":"#32495b","xtick.color":"#445968","ytick.color":"#445968","axes.titleweight":"bold"})
blue="#17699c";green="#008573";orange="#bd5325";grey="#536579"
def plot():
    sc=rows("scores.csv");it=rows("iteration_summary.csv");tc=rows("net_time.csv")
    fig,axs=plt.subplots(2,2,figsize=(13.4,8.9))
    fig.subplots_adjust(top=.837,left=.08,right=.96,bottom=.125,hspace=.56,wspace=.23)
    fig.text(.033,.939,"03    样本效率与迭代成本",weight="bold",fontsize=22)
    fig.text(.034,.89,"开发集  •  种子 11 / 29 / 47    |    上排为域内 18 图的健康误差，下排为 30 图、420 个右端的配对结果。",color=grey,fontsize=12)
    sizes=[25,50,100,130]
    for a,arm in zip(axs[0],("0aP","0bP")):
        for stage,color,ls,lab in (("common",grey,"--","共同 5,900 步"),("best",green,"-","各自最佳轮")):
            y=np.array([[100*float(r["E"]) for r in sc if r["method"]==arm+"_"+str(n) and r["output"]=="model"
                        and r["stage"]==stage and r["domain"]=="ID"] for n in sizes])
            a.fill_between(sizes,y.min(1),y.max(1),color=color,alpha=.105,lw=0)
            a.plot(sizes,y.mean(1),ls,color=color,linewidth=2.2,marker="o",label=lab)
        a.set_title(("A   直接预测   0a-P" if arm=="0aP" else "B   位移恢复   0b-P  ·  主曲线"),loc="left",pad=10)
        a.set_xticks(sizes);a.set_xlabel("训练父组数");a.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
        a.set_ylim((10.75,15.65) if arm=="0aP" else (38.4,44.9));a.legend(loc="upper right",ncols=2,fontsize=10,frameon=False)
    a=axs[1,0];ts=[0,2,5,10,20]
    for warm,col,name in ((False,blue,"Classic-PCG"),(True,orange,"Arm-2")):
        y=[100*np.mean([float(r["E"]) for r in it if r["scale"]=="all" and r["mode"]=="T"+str(t) and (r["seed"]!="0")==warm]) for t in ts]
        a.plot(ts,y,color=col,lw=2.3,marker="o",label=name)
        a.text(20.6,y[-1],f"{y[-1]:.1f}%",color=col,va="center")
    a.set_title("C   固定步数下的总量误差",loc="left",pad=10)
    a.set_xlim(-.8,24);a.set_xticks(ts);a.set_ylim(0,108);a.set_xlabel("PCG 迭代步数");a.yaxis.set_major_formatter(PercentFormatter(100));a.legend(frameon=False)
    a=axs[1,1]
    for k,offset,col,name in (("cold_ms",-.18,blue,"Classic-PCG"),("warm_ms",.18,orange,"Arm-2")):
        y=[float(next(r[k] for r in tc if r["scope"]=="all_dev" and r["seed"]=="pooled" and r["scale"]=="all" and r["mode"]=="eps"+str(t))) for t in [2,4,6]]
        bars=a.bar(np.arange(3)+offset,y,width=.34,color=col,label=name)
        a.bar_label(bars,fmt="%.2f",fontsize=10,padding=2)
    a.set_title("D   达到同一真残差容差的平均耗时（ms）",loc="left",pad=10)
    a.set_xticks(range(3),["$10^{-2}$","$10^{-4}$","$10^{-6}$"])
    a.set_xlabel("真残差相对容差");a.set_ylim(0,26);a.legend(loc="upper left",ncols=2,frameon=False)
    for a in axs.flat:
        a.grid(axis="y",color="#dce4e9",linewidth=.8);a.set_axisbelow(True)
        for s in a.spines.values():s.set_visible(False)
        a.tick_params(axis="both",length=0,pad=6)
    fig.text(.034,.028,"阴影为三个种子的范围，两张曲线图纵轴不同。迭代耗时含组装、构图、初值和恢复。CPU 同址，文件读取另计。",fontsize=10,color=grey)
    fig.savefig(R/"development.png",dpi=150);plt.close(fig)
if __name__=="__main__":plot()
