"""Native data plots and axonometric views. All input arrays are the archived study arrays."""
from common07 import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch,Rectangle
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager as fm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D=R/'test';G=R/'figures';G.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10.1,'axes.labelsize':10,
 'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':True,
 'legend.fontsize':9.4,'legend.frameon':False,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
 'axes.edgecolor':'#32434d','text.color':'#162733','axes.labelcolor':'#162733',
 'xtick.color':'#32434d','ytick.color':'#32434d','xtick.major.size':3,'ytick.major.size':3,
 'mathtext.fontset':'stix','pdf.fonttype':42})
blue='#155781';cyan='#148a8b';red='#b7462c';orange='#d18a23';gray='#778b99';black='#142d3d';light='#becdd5'
def save(fig,n):
    fig.savefig(G/(n+'.png'),dpi=440,bbox_inches='tight',pad_inches=.045,facecolor='white')
    plt.close(fig)
def base(ax,axis='y'):
    ax.grid(axis=axis,color='#d8e0e4',lw=.45,zorder=0);ax.set_axisbelow(True)
def label(ax,s,y=-.14):
    ax.text(.5,y,s,va='top',ha='center',fontsize=10.3,transform=ax.transAxes)
def wire(ax,x,mode='grid',extra=0):
    p=x['xyz_m'];ed=x['connectivity'];p=p-p.mean(0)
    X,Y,Z=p.T
    v=np.c_[X-.55*Y,.24*X+.46*Y+1.1*Z] if mode=='grid' else np.c_[X-.45*Y,.055*X+.36*Y+Z]
    lines=v[ed]
    if mode=='grid':
        for role,col,w in [('lower_chord',cyan,.43),('web','#8a9ca8',.31),('upper_chord',blue,.67)]:
            mask=x['member_role']==role
            if extra and role=='upper_chord':
                dv=abs(p[ed[:,0]]-p[ed[:,1]]);sub=mask&(dv[:,0]>1e-6)&(dv[:,1]>1e-6)
                mask=mask&~sub;ax.add_collection(LineCollection(lines[sub],colors=red,lw=.88,zorder=4))
            ax.add_collection(LineCollection(lines[mask],colors=col,lw=w))
    else:
        ax.add_collection(LineCollection(lines,colors=blue,lw=.72))
    f=np.unique(x['fixed']//3)
    ax.scatter(*v[f].T,s=11 if len(f)<8 else 6,c=red,marker='^',lw=.2,edgecolor='white',zorder=5)
    ax.autoscale();ax.set_aspect('equal');ax.margins(.045,.07);ax.axis('off')
def grid():
    fig,axes=plt.subplots(1,3,figsize=(6,1.5));fig.subplots_adjust(wspace=.05)
    for ax,f,k in zip(axes,['F1','C1','C2'],['(a)  平板网架','(b)  柱面网架','(c)  球面网架']):
        x=load(D/'inputs'/f'exam_{f}_S1_03.npz');wire(ax,x)
        ax.set_anchor('S');label(ax,k,-.035)
    save(fig,'grids')
    fig,axes=plt.subplots(1,3,figsize=(6,1.45),gridspec_kw={'width_ratios':[1,1,1.16]});fig.subplots_adjust(wspace=.05)
    for i,(ax,f,k) in enumerate(zip(axes,['dev_F1_S1_01_control','dev_F1_S1_01_primary','box05_1_primary'],['(a)  原网架','(b)  上弦加斜杆','(c)  箱形桁架'])):
        x=load(S/'05/sample52/arrays'/(f+'.npz'));wire(ax,x,'grid' if i<2 else 'box',i==1)
        ax.set_anchor('S');label(ax,k,-.04)
    save(fig,'topology')
def loads():
    fig,axs=plt.subplots(2,3,figsize=(6,2.88));fig.subplots_adjust(wspace=.22,hspace=.46)
    labels=['(a)  单侧偏雪','(b)  条带增强风','(c)  单格斑块','(d)  两端条带雪','(e)  四角增强风','(f)  节点集中力']
    for j,ax in enumerate(axs.ravel()):
        ax.set_xlim(-.05,1.05);ax.set_ylim(-.03,.65);ax.set_aspect('equal');ax.axis('off')
        if j in (1,4):ax.add_patch(Rectangle((0,0),1,.6,facecolor='#e6f3f2'))
        boxes={0:[(0,0,.325,.6)],1:[(0,0,.225,.6)],2:[(.6,.3,.1,.1)],3:[(0,0,.2,.6),(.8,0,.2,.6)],
               4:[(x,y,.2,.12) for x,y in product((0,.8),(0,.48))]}.get(j,[])
        for x,y,w,h in boxes:ax.add_patch(Rectangle((x,y),w,h,facecolor=[blue,cyan,red,blue,cyan][j],alpha=.85))
        for k in range(11):ax.plot([k/10]*2,[0,.6],color=gray,lw=.38,alpha=.85)
        for k in range(7):ax.plot([0,1],[k/10]*2,color=gray,lw=.38,alpha=.85)
        ax.add_patch(Rectangle((0,0),1,.6,facecolor='none',edgecolor=black,lw=.68))
        if j==5:ax.scatter(.6,.3,s=36,c=red,zorder=5,edgecolor='white',lw=.5)
        label(ax,labels[j],-.04)
    save(fig,'loads')
def network():
    fig,ax=plt.subplots(figsize=(6.12,2.66));ax.set_xlim(0,6.12);ax.set_ylim(0,2.66);ax.axis('off')
    def node(x,y,w,h,txt,c=blue):
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='white',ec=c,lw=.88,zorder=3))
        ax.text(x,y,txt,fontsize=9.55,va='center',ha='center',linespacing=1.35,zorder=4)
    def arrow(x,y,a,b,c=black):
        ax.add_patch(FancyArrowPatch((x,y),(a,b),arrowstyle='-|>',color=c,lw=.82,mutation_scale=9,shrinkA=0,shrinkB=0,zorder=2))
    for y,txt,c in [(2.19,'结构输入',gray),(1.3,'自由节点力',blue),(.4,'约束节点力',gray)]:node(.68,y,1.31,.55,txt,c)
    for y,txt,sub,c in [(2.19,'结构门控','全局输出基',gray),(1.30,'荷载投影','全局响应',blue),(.4,'局部消息','四步传播',cyan)]:
        node(2.31,y,1.28,.55,txt,c);node(3.9,y,1.22,.55,sub,c);arrow(2.95,y,3.29,y,c)
    arrow(1.335,2.19,1.67,2.19);arrow(1.335,1.3,1.67,1.3)
    ax.plot([1.48,1.48],[.4,1.3],lw=.78,color=cyan);arrow(1.48,.4,1.67,.4,cyan)
    arrow(2.31,1.915,2.31,1.575);arrow(3.9,1.915,3.9,1.575)
    node(5.47,1.31,1.20,1.05,'响应叠加\n位移、轴力\n约束内力',blue)
    arrow(4.51,1.30,4.87,1.3)
    ax.plot([4.51,4.70,4.70],[.4,.4,.98],color=cyan,lw=.78);arrow(4.70,.98,4.87,.98,cyan)
    ax.text(5.45,2.19,'直接预测',ha='center',va='center',fontsize=10.3,color=blue)
    node(5.47,.29,1.2,.42,'扣除外力',gray)
    arrow(5.47,.785,5.47,.50);ax.plot([.68,.68,4.68],[.125,.01,.01],lw=.76,color=gray);arrow(4.68,.01,4.87,.20,gray)
    save(fig,'network')
def propagation():
    z=load(S/'02/views/dev/dev_F1_S3_01/inputs.npz');p=z['xyz_m'];e=z['connectivity'];i,j=e.T
    xyz=p-p.mean(0);X,Y,Z=xyz.T
    v=np.c_[X-.52*Y,.25*X+.44*Y+1.1*Z]
    top=np.unique(e[z['member_role']=='upper_chord'])
    s=top[norm(xyz[top,:2],axis=1).argmin()]
    dist=dijkstra(coo_matrix((np.ones(len(i)),(i,j)),shape=(len(p),len(p))).tocsr(),indices=s,directed=False,unweighted=True)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.0,1.96),gridspec_kw={'width_ratios':[1.06,1]});fig.subplots_adjust(wspace=.26)
    for mask,col,lw in [(dist[e].min(1)>4,'#a9b9c3',.34),(dist[e].min(1)<=4,blue,.56)]:
        ax.add_collection(LineCollection(v[e[mask]],colors=col,lw=lw))
    ax.scatter(*v[s],c=red,edgecolor='white',lw=.75,s=34,zorder=4);ax.autoscale();ax.axis('off');ax.set_aspect('equal')
    ax.annotate('力源',xy=v[s],xytext=(.76,.89),textcoords='axes fraction',color=red,ha='center',
                  arrowprops=dict(arrowstyle='->',color=red,lw=.9))
    fig.text(.31,-.085,'(a)  四步传播可达范围',ha='center',va='top',fontsize=10.3)
    z0=read(S/'03/bounds_summary.csv')[:5];x=np.arange(5)
    val=np.array([int(h['above2']) for h in z0])
    bx.bar(x,val,width=.58,color=[blue,blue,blue,cyan,cyan]);base(bx)
    bx.set_xticks(x,['半雪','偏雪1','偏雪2','斑块1','斑块2'],fontsize=8.8)
    bx.set_ylim(0,32);bx.set_yticks(range(0,31,10));bx.set_ylabel('超限结构数')
    for i,y in enumerate(val):bx.text(i,y+.45,str(y),ha='center',va='bottom',fontsize=9)
    label(bx,'(b)  远场轴力下界超过 2% 的数量',-.21)
    save(fig,'reach')
def number(k):
    return [r for r in read(D/'summary.csv') if r['scope']==k and r['group']=='inner']
def show_effect():
    data=read(D/'paired.csv')
    fig,ax=plt.subplots(figsize=(5.83,2.05));base(ax,'x')
    comb=[('load','内插','空间荷载主效应'),('architecture','内插','局部传播主效应'),('interaction','内插','交互效应'),('B00-B11','内插','两项共同改变'),('B00-B11','模板','两项共同改变')]
    ticks=[]
    for i,(k,s,label1) in enumerate(comb):
        r,=[r for r in data if r['scope']=='all' and r['q']=='E' and r['group']==('inner' if i<4 else 'template') and r['effect']==k]
        x,l,h=[float(r[q])*100 for q in ['difference','lo','hi']]
        c=red if x<0 else blue
        ax.plot([l,h],[i,i],lw=1.35,c=c);ax.scatter([x],[i],marker='o',s=25,color=c,zorder=4,edgecolor='white',lw=.45)
        ax.plot([l,h],[i,i],'|',ms=6,c=c);ticks.append(label1+'（'+s+'）')
        ax.text(h+(.11 if x>=0 else .31),i,'%+.2f'%x,va='center',ha='left',color=c,fontsize=9.5)
    ax.set_yticks(range(5),ticks);ax.set_ylim(4.48,-.48);ax.axvline(0,c=gray,lw=.8)
    ax.set_xlabel('综合误差的减少量（百分点）');ax.set_xlim(-1,4.95);ax.set_xticks(range(-1,5));save(fig,'effect')
if __name__=='__main__':grid();loads();network();propagation();show_effect()
