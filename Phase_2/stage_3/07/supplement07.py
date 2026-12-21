"""Development diagnostics and summaries from archived tables, no selection or prediction."""
from figures07 import *
from statistics import mean
def local():
    rows=read(S/'03/condition_B.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(6.05,2.23),gridspec_kw={'width_ratios':[1,1.32]})
    fig.subplots_adjust(wspace=.41)
    # Proportion of nonnegative parts in the actual mean square error of the global model.
    raw=np.array([[.018574,9.07e-31,.032314],[.034186,1.17e-30,.051841],[.261849,.114890,2.590284]])
    x=np.arange(3);low=raw[:,0]/raw[:,2]*100;mid=raw[:,1]/raw[:,2]*100
    a.bar(x,low,width=.56,color=blue,label='输出限制')
    a.bar(x,mid,width=.56,bottom=low,color=red,label='编码新增')
    a.bar(x,100-low-mid,width=.56,bottom=low+mid,color='#b9cbd7',label='其余误差')
    a.set_ylabel('占实际误差平方比例（%）',labelpad=1)
    a.set_xticks(x,['原组合','基本载','集中力']);a.set_ylim(0,102)
    a.legend(ncol=3,bbox_to_anchor=(1.22,1.04),loc='lower right',columnspacing=.7,handlelength=.85,handletextpad=.3,fontsize=8.6,borderaxespad=0)
    for i,(key,col,lab) in enumerate([('B01',gray,'B01'),('B11',blue,'B11'),('off',red,'B11 关局部支路')]):
        v=[mean(float(r[key+'_'+h]) for r in rows if r['q']==q) for q in 'uNR' for h in ['near','far']]
        b.bar(np.arange(6)+.25*(i-1),v,color=col,width=.234,label=lab)
    b.set_ylabel('归一误差平方贡献',labelpad=1)
    b.set_xticks(range(6),['近','远']*3)
    for i,h in enumerate(['位移','轴力','反力']):
        b.text((2*i+1)/6,-.16,h,va='top',ha='center',transform=b.transAxes)
    b.legend(ncol=3,bbox_to_anchor=(.49,1.04),loc='lower center',columnspacing=.74,handlelength=.85,handletextpad=.32,fontsize=8.6,borderaxespad=0)
    for j in (1.5,3.5):b.axvline(j,color=light,ls='--',lw=.6)
    label(a,'(a)  全局模型的误差组成',-.33);label(b,'(b)  集中力作用下的近、远场误差',-.33)
    base(a);base(b);save(fig,'near')
def tail():
    data=read(D/'summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(6,2.06),sharey=True);fig.subplots_adjust(wspace=.17)
    for ax,(g,t) in zip(axes,[('u','(a)  位移'),('N','(b)  轴力')]):
        for arm,col,m in [('B11',blue,'o'),('M',red,'^')]:
            q=[next(r for r in data if r['arm']==arm and r['scope']=='S'+str(i) and r['group']=='inner') for i in range(1,6)]
            for k,ls in [(g,'-'),(g+'_P95','--')]:
                vals=[100*float(r[k]) for r in q]
                ax.plot(range(1,6),vals,marker=m,ms=4.4,mfc='white' if ls=='--' else col,color=col,ls=ls,lw=1.05,label=('S' if arm=='B11' else 'M')+(' 平均' if ls=='-' else ' 第95百分位'))
        ax.set_xticks(range(1,6),['S'+str(i) for i in range(1,6)]);ax.set_xlim(.78,5.22)
        ax.set_ylim(0,66);ax.set_yticks(range(0,61,10));base(ax);label(ax,t,-.22)
    axes[0].set_ylabel('相对误差（%）')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.52,.89),columnspacing=1.12,handlelength=1.8,handletextpad=.4)
    save(fig,'tail')
def iters():
    rows=[r for p in sorted((S.parent/'stage_2/03/pcg').glob('dev*.csv')) for r in read(p) if r['key'].startswith('H__')]
    assert len(rows)==30*2*4*8
    modes=['T0','T2','T5','T10','T20','eps2','eps4','eps6'];data=[]
    fig,(a,b)=plt.subplots(1,2,figsize=(6.1,2.1));fig.subplots_adjust(wspace=.45)
    for meth,col,ma,name in [('Classic',blue,'o','零初值'),('Arm2',red,'^','网络初值')]:
        z=[]
        for m in modes:
            group=[r for r in rows if r['method']==meth and r['mode']==m]
            assert len(group)==(60 if meth=='Classic' else 180)
            assert all(r['status']=='fixed' if m.startswith('T') else float(r['residual'])<=10**(-int(m[-1])) for r in group)
            v=dict(method=meth,mode=m,n=len(group),**{q:mean(float(r[q]) for r in group) for q in ('E','u','N','R','residual','it','total_s')})
            data.append(v);z.append(v)
        a.plot([0,2,5,10,20],[100*r['E'] for r in z[:5]],color=col,ls='-' if ma=='o' else '--',marker=ma,label=name,ms=4.5,lw=1.1)
        b.semilogy([1000*r['total_s'] for r in z[5:]],[100*r['E'] for r in z[5:]],color=col,ls='-' if ma=='o' else '--',marker=ma,ms=4.5,lw=1.1)
    a.set_xticks([0,2,5,10,15,20]);a.set_xlabel('迭代步数');a.set_ylabel('综合误差（%）')
    a.set_ylim(15,105);a.set_yticks([20,40,60,80,100]);a.legend(loc='upper right',handlelength=1.7)
    b.set_xlabel('单工况用时（ms）');b.set_xlim(8.2,22.25);b.set_ylim(1.3e-6,.45);b.set_yticks([1e-5,1e-4,1e-3,1e-2,1e-1])
    b.set_ylabel('综合误差（%）')
    for ax,title in [(a,'(a)  固定迭代步数'),(b,'(b)  指定残差容限')]:base(ax);label(ax,title,-.345)
    save(fig,'iters');table(R/'dev/iters.csv',data)
def gradmap():
    import model03 as mod
    t='dev_F1_S3_01';info=next(r for r in read(R/'dev/grad_coordinates.csv') if r['tag']==t and r['channel']=='u')
    x=mod.dev.inputs(t,['C06']);ids=mod.dev.ids(t);member=np.asarray(ids['member_ids'],int)
    coord=x['xyz_m'];ed=x['connectivity'];z=load(R/'dev/grad_all.npz')
    assert np.array_equal(z[t+'_members'],member)
    k=list(map(int,ids['node_ids'])).index(int(info['target_id']))
    # Axonometric wireframe separation of the two layers, identical projection.
    p=coord-coord.mean(0);X,Y,Z=p.T;V=np.c_[X-.47*Y,.54*Y+Z*2.8]
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.55));fig.subplots_adjust(wspace=.09)
    highlights=[]
    for ax,key,cap in zip(axes,[t+'_FE',t+'_11'],['(a)  有限元伴随法','(b)  B11 自动微分']):
        g=z[key][0];sel=np.argsort(-abs(g),kind='stable')[:10];highlights.append(sel)
        ax.add_collection(LineCollection(V[ed],colors='#b8c7d1',linewidths=.28,alpha=.78))
        ax.add_collection(LineCollection(V[ed[sel]],colors=red,lw=1.75,zorder=3))
        ax.scatter(V[k,0],V[k,1],s=25,c=blue,edgecolor='white',lw=.6,zorder=5)
        ax.set_aspect('equal');ax.autoscale();ax.margins(.025,.035);ax.axis('off');label(ax,cap,-.05)
    print('gradient top members',[list(member[s]) for s in highlights])
    save(fig,'gradmap')
if __name__=='__main__':local();tail();iters();gradmap()
