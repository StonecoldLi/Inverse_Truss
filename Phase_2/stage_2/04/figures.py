"""Render only the saved evaluation tables. No training, predictions or labels."""
from tables import *
os.environ.setdefault("MPLCONFIGDIR",str(Path(os.environ.get("TEMP","."))/"mpl_astra04"))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
fg="#172f43";grey="#4c6270";blue="#1467a1";teal="#008271";rust="#b65127";violet="#695589"
mpl.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
      "axes.unicode_minus":False,"font.size":10.5,"text.color":fg,"axes.labelcolor":grey,
      "xtick.color":grey,"ytick.color":fg,"axes.titleweight":"bold","pdf.fonttype":42})
def canvas(title,sub,foot,n=3,height=6.2):
    f,axes=plt.subplots(1,n,figsize=(13.5,height))
    f.subplots_adjust(top=.74,left=.115,right=.972,bottom=.19,wspace=.22)
    f.text(.04,.91,title,weight="bold",fontsize=20)
    f.text(.041,.848,sub,color=grey,fontsize=11)
    f.text(.04,.04,foot,color=grey,fontsize=10)
    for a in axes:
        a.set_axisbelow(True);a.grid(axis="x",c="#dbe4e6",lw=.8)
        for s in a.spines.values():s.set_visible(False)
        a.tick_params(length=0,pad=6)
    return f,axes
def emit(f,name):
    for fmt in ["pdf","png"]:
        f.savefig(file("figures/"+name+"."+fmt),dpi=155,metadata={"CreationDate":None,"ModDate":None} if fmt=="pdf" else {})
    plt.close(f)
def response():
    data={(r["panel"],r["method"],r["subset"]):r for r in rows(O/"tables/ABCD.csv")}
    def get(panel,m,subset="all"):return data[panel,m,subset]
    series=[("0aH_130","0a-H"),("0aP_130","0a-P"),("0bH_130","0b-H"),("0bP_130","0b-P"),
            ("1aP_130","1a-P"),("1bP_130","1b-P"),("Classic_T20","Classic / 20"),("Arm2_T20","Arm-2 / 20"),
            ("Classic_eps6","Classic / 容差"),("Arm2_eps6","Arm-2 / 容差"),("LU","Exact-FE")]
    f,axes=canvas("图 3-1    结构与荷载变化下的总量误差（%）","自由位移、轴力、支座反力的相对 L2 等权均值    /    父组等权，学习方法取三种子均值    /    数值越低越好",
        "横线为父组分层配对重抽 2,000 次的 95% 区间。C 每格仅 1 图，省略区间。定容差按真残差 1e-6 停止，<0.01% 的结果见原表。",height=7.1)
    for j,(panel,title,c) in enumerate([("A","A   未见结构    40 图 × 30 载",blue),("C_new","C   已知几何新载    9 图 × 1 载",teal),("D","D   双未见    40 图 × 1 载",rust)]):
        a=axes[j];a.set_title(title,loc="left",pad=15,color=c,fontsize=12.5)
        a.set_xlim(-3,190);a.set_xticks([0,50,100,150],["0","50%","100%","150%"])
        a.set_yticks(range(len(series)),[s[1] for s in series] if j==0 else [""]*len(series));a.set_ylim(len(series)-.5,-.5)
        for y,(m,label) in enumerate(series):
            z=get(panel,m);v=float(z["E"])*100;hi=float(z["hi"] or z["E"])*100
            a.plot([0,v],[y,y],c=c,lw=5,alpha=.18,solid_capstyle="round")
            if z["lo"]:a.plot([float(z["lo"])*100,hi],[y,y],c=c,lw=1.7)
            a.scatter(v,y,s=29,c=c,zorder=4)
            a.text(hi+4,y,f"{v:.1f}" if v>.01 else "<0.01",va="center",color=fg,fontsize=10)
    emit(f,"3-1")
    f,axes=canvas("尺度与约束变化的影响","组合模板保持一致，跨尺度对照复用 S3–S5 同一批 26 个父组。右图将支承和矢高变化分开统计。",
        "S1–S3 对混合训练为已见尺度。矢高 95% 与 105% 仅覆盖 C1、C2 的 6 个训练父组，各比较随形重算与固定节点力。",n=2,height=5.9)
    a,b=axes
    a.set_title("B   0a-P 跨尺度误差",loc="left",pad=12)
    for m,l,c in [("0aP_small87","仅 S1–S2，87 图",rust),("0aP_mixed87","混合，87 图",teal),("0aP_130","混合，130 图",blue)]:
        u=[float(get("B",m,"S"+str(i))["E"]) for i in (3,4,5)]
        a.plot([3,4,5],u,"o-",label=l,color=c,lw=2)
    a.grid(False);a.grid(axis="y",c="#dbe4e6");a.set_xticks([3,4,5],["S3 · 8 图","S4 · 9 图","S5 · 9 图"])
    a.set_ylim(bottom=0);a.yaxis.set_major_formatter(PercentFormatter(1));a.legend(frameon=False,loc="upper left")
    b.set_title("C   条件变化误差",loc="left",pad=12)
    labels=["改变支承","95% 随形","95% 固定","105% 随形","105% 固定"]
    for i,(m,name,c) in enumerate([("0aP_130","0a-P",blue),("0bP_130","0b-P",teal)]):
        vals=[float(get("C_"+s,m)["E"]) for s in ["support","rise095_follow","rise095_fixed","rise105_follow","rise105_fixed"]]
        b.barh(np.arange(5)+(i-.5)*.34,vals,height=.29,color=c,label=name)
    b.set_yticks(range(5),labels);b.invert_yaxis();b.xaxis.set_major_formatter(PercentFormatter(1));b.legend(frameon=False,loc="lower right")
    emit(f,"B-C")
def direction():
    rows32=rows(O/"tables/3-2.csv")
    for mech in "MG":
        yy=[("0aP_130","0a-P"),("0bP_130","0b-P"),("1aP_130","1a-P"),("1bP_130","1b-P"),
            ("Classic_T20","Classic / 20"),("Arm2_T20","Arm-2 / 20"),("LU","Exact-FE")]
        f,axes=canvas(f"表 E    {mech} 机制下的增量与导数方向","C06   /   15 个测试父组，26,320 根杆   /   增量从 0 到 10%，导数在 10% 处求值   /   父组等权",
            "蓝色表示位移，绿色表示轴力，橙色表示反力。左图只计强增量，虚线为零变化基准。中、右图只计强且有效的同杆方向，虚线为理想值。")
        for i,(k,title) in enumerate([("relative","强增量相对误差"),("cos","同杆余弦"),("ratio","导数幅值比")]):
            a=axes[i];a.set_title(title,loc="left",pad=12);a.axvline(1,color=grey,ls="--",lw=1)
            for j,(q,c) in enumerate(zip(Q,[blue,teal,rust])):
                vals=[]
                for m,_ in yy:
                    z,=[r for r in rows32 if (r["mode"],r["q"],r["method"])==(mech,q,m) and float(r["d"])==.1]
                    vals.append(float(z[k]) if z[k] else np.nan)
                a.scatter(vals,np.arange(len(yy))+(j-1)*.22,s=30,color=c,marker=["o","s","^"][j],zorder=3)
            if k=="cos":a.set_xlim(-.55,1.08)
            else:
                a.set_xlim(-.06,3.38)
                tick=[0,1,2,3]
                a.set_xticks(tick,[f"{t:.0%}" if k=="relative" else str(t) for t in tick],rotation=32 if len(tick)>5 else 0)
            a.set_yticks(range(len(yy)),[s[1] for s in yy] if i==0 else [""]*len(yy));a.set_ylim(len(yy)-.6,-.65)
        emit(f,"E-"+mech)
if __name__=="__main__":
    response()
    if (O/"tables/3-2.csv").exists():direction()
