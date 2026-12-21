from figures07 import *
def subrow(data,**kw):
    rec,=[r for r in data if all(r[k]==v for k,v in kw.items())]
    return rec
def wind():
    fig,(a,b)=plt.subplots(1,2,figsize=(6.22,2.18),gridspec_kw={'width_ratios':[1,1.28]});fig.subplots_adjust(wspace=.41)
    colors=(blue,red);s=read(D/'summary.csv');z=read(D/'wind_summary.csv')
    for j,(g,t) in enumerate([('inner','内插'),('outer','外推'),('X','四角')]):
        r=subrow(s,arm='B11',group=g+'_W',scope='all')
        d=subrow(z,arm='B11',group=g)
        for k,v in enumerate([float(r['E']),float(d['E_mean'])]):
            x=j+(k-.5)*.36
            a.bar(x,v*100,width=.33,color=colors[k])
            a.text(x,v*100+1.1,'%.1f'%(100*v),ha='center',fontsize=8.9)
    base(a);a.set_xticks(np.arange(3),['内插','外推','四角'])
    a.set_ylabel('综合误差（%）');a.set_ylim(0,72);a.set_yticks([0,20,40,60])
    a.legend(handles=[Rectangle((0,0),1,1,fc=c,label=s) for c,s in zip(colors,['总量','增量'])],loc='upper left',borderaxespad=.12)
    v=read(D/'projection.csv')
    items=[r for r in v if r['space']=='all_development' and r['role']=='main' and r['kind']=='W' and r['group']=='X']
    for k in [1,0]:
        w=[r for r in items if int(r['derived'])==k]
        b.scatter([float(r['eta']) for r in w],[float(r['eta_raw']) for r in w],c=colors[k],s=11,alpha=.65,
           marker=['o','^'][k],edgecolor='none')
    b.set_xlim(-.04,1);b.set_ylim(-.04,1);b.set_xticks(np.arange(0,1.01,.25));b.set_yticks(np.arange(0,1.01,.25))
    b.axhline(.3,ls='--',lw=.8,c=gray);b.axvline(.3,ls='--',lw=.8,c=gray)
    b.plot([0,1],[0,1],lw=.65,c=gray);b.set_xlabel('截断投影残差 η');b.set_ylabel('原空间投影残差')
    b.text(.015,.81,'附加吸力\n112/120',color=red,ha='left',va='center',fontsize=9)
    b.text(.67,.043,'四角风  0/120',color=blue,ha='center',va='center',fontsize=9)
    fig.text(.265,-.185,'(a)  三类风荷载误差',ha='center')
    fig.text(.718,-.185,'(b)  四角风的投影残差',ha='center')
    save(fig,'wind')
def scale():
    v=read(D/'per_structure.csv')
    z=[r for r in v if r['group']=='inner' and r['arm'] in ('B11','M')]
    fig,(a,b)=plt.subplots(1,2,figsize=(6.27,2.34),sharey=True);fig.subplots_adjust(wspace=.12)
    for ax,arm,title in zip([a,b],['B11','M'],['(a)  小尺度训练 S','(b)  混合尺度训练 M']):
        base(ax);ax.set_xlim(80,4710);ax.set_ylim(5,49);ax.set_xticks([500,1500,2500,3500,4500]);ax.set_yticks([10,20,30,40])
        ax.axvline(2000,c=gray,lw=.8,ls='--')
        for f,c,mark in zip(['F1','C1','C2'],[blue,red,cyan],['o','^','s']):
            h=[r for r in z if r['arm']==arm and r['family']==f]
            for de in [True,False]:
                rows=[r for r in h if (r['grid_class']=='design')==de]
                groups=sorted(set(r['tag'] for r in rows))
                x=[int(next(r['bars'] for r in rows if r['tag']==t)) for t in groups]
                y=[100*np.mean([float(r['E']) for r in rows if r['tag']==t]) for t in groups]
                ax.scatter(x,y,marker=mark,s=19,facecolor=c if de else 'white',edgecolor=c,lw=.85,zorder=4)
        ax.set_xlabel('杆件数');label(ax,title,-.29)
    a.set_ylabel('内插综合误差（%）')
    fig.legend(handles=[Line2D([0],[0],marker=mark,ms=5,lw=0,color=c,label=f) for f,c,mark in zip(['平板','柱面','球面'],[blue,red,cyan],['o','^','s'])]+[Line2D([0],[0],marker='o',ms=5,lw=0,markerfacecolor='white',color=black,label='空心表示新网格尺寸')],ncol=4,loc='upper center',bbox_to_anchor=(.53,1.08),columnspacing=1.3,handletextpad=.25)
    save(fig,'scale')
def field():
    row=read(D/'worst_inner.csv')[0];t=row['tag'];case=row['key'];seed=row['seed']
    dt=subrow(read(D/'inputs.csv'),tag=t)
    x=load(D/'inputs'/(t+'.npz'));ids=load(D/'ids'/(t+'.npz'))
    k=dt['keys'].split().index(case);p=x['xyz_m'];edges=x['connectivity']
    top=np.unique(edges[x['member_role']=='upper_chord'])
    grid=np.full((int(dt['n'])+1,int(dt['m'])+1),-1)
    xy=p[top,:2];xy=xy-xy.min(0);L=xy.max(0);ij=np.rint(xy/L*[int(dt['m']),int(dt['n'])]).astype(int)
    grid[ij[:,1],ij[:,0]]=top
    assert np.all(grid>=0)
    F=load(D/'references'/(t+'.npz'));H=load(D/'predictions'/t/('B11_'+seed+'_20000.npz'))
    bars=[];fig,axes=plt.subplots(1,3,figsize=(6.38,1.95));fig.subplots_adjust(wspace=.28)
    for z in [F,H]:
        v=np.zeros(p.size);v[x['free']]=z['u'][k]*1000;bars.append(v[2::3][grid])
    bars.append(bars[1]-bars[0])
    r=np.ceil(np.max(np.abs(bars)))
    cm=LinearSegmentedColormap.from_list('dis',['#133d70','#3384b2','#abd8e5','#fcfcf7','#fed7b6','#d87842','#a12822'])
    for i,(ax,v,name) in enumerate(zip(axes,bars,['(a)  有限元解','(b)  直接预测','(c)  预测减有限元'])):
        h=ax.pcolormesh(np.linspace(0,L[0],v.shape[1]),np.linspace(0,L[1],v.shape[0]),v,shading='gouraud',cmap=cm,vmin=-r,vmax=r)
        if i<2:
            iy,ix=np.unravel_index(abs(v).argmax(),v.shape)
            ax.scatter(ix*L[0]/(v.shape[1]-1),iy*L[1]/(v.shape[0]-1),s=24,marker='o',fc='#ffffff',ec=black,lw=.7,zorder=3,clip_on=False)
        ax.axvline(.325*L[0],ls='--',lw=.73,c=black)
        ax.set_xlim(0,L[0]);ax.set_ylim(0,L[1])
        ax.set_xticks([0,40,80]);ax.set_yticks([0,20,40])
        ax.tick_params(labelsize=8.6,pad=1);ax.set_aspect('equal')
        label(ax,name,-.27)
    c=fig.colorbar(h,ax=axes,orientation='horizontal',shrink=.73,pad=.29,aspect=38,fraction=.072)
    c.set_ticks([-r,-r/2,0,r/2,r]);c.set_label('竖向位移或位移差（mm）',labelpad=1)
    save(fig,'field')
    # Envelope for all members, not just those within a particular percentile.
    y,f=F['N'][:30]/1000,H['N'][:30]/1000
    fig,(a,b)=plt.subplots(1,2,figsize=(5.95,2.27));fig.subplots_adjust(wspace=.41)
    res={}
    for ax,sgn,title,cl in [(a,1,'(a)  最大拉力',blue),(b,-1,'(b)  最大压力绝对值',red)]:
        true=(sgn*y).max(0);pred=(sgn*f).max(0)
        ii=true>0;true=true[ii];pred=pred[ii]
        lo=min(0,pred.min());hi=max(true.max(),pred.max())
        ax.plot([0,hi],[0,hi],c=black,lw=.84,zorder=3,ls='--')
        ax.scatter(true,pred,s=5,lw=0,c=cl,alpha=.5)
        ax.set_xlim(-hi*.036,hi*1.04);ax.set_ylim(lo-.045*hi,hi*1.04)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4));ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel('有限元包络值（kN）');ax.set_ylabel('预测同向极值（kN）')
        ax.text(.04,.965,'n = '+str(sum(ii)),transform=ax.transAxes,va='top',fontsize=9)
        label(ax,title,-.33);base(ax)
        res[str(sgn)]=dict(count=int(sum(ii)),MAE=abs(true-pred).mean(),nonpositive=(pred<=0).sum(),FE_peak=true.max(),pred_peak=pred.max(),
        true_id=str(ids['member_ids'][ii][true.argmax()]),pred_id=str(ids['member_ids'][ii][pred.argmax()]))
    save(fig,'envelope')
    dump(G/'case.json',dict(tag=t,key=case,seed=seed,upper_min=[v.min() for v in bars],upper_max=[v.max() for v in bars],envelopes=res))
def penalties():
    rows=[]
    for t in read(D/'roster.csv'):
        a=read(D/'chunks'/t['seat_id']/'scores.csv')
        data={(z['arm'],z['seed'],z['key']):z for z in a if z['group']=='inner' and z['mode']=='fixed'}
        for (arm,s,k),z in data.items():
            if arm not in ('energy','balance'):continue
            ref=data['hard',s,k]
            rows.append((arm,float(z['equil'])/float(ref['equil']),100*(float(z['E'])-float(ref['E']))))
    fig,(a,b)=plt.subplots(1,2,figsize=(6.0,2.16),sharey=True);fig.subplots_adjust(wspace=.12)
    lim=max(abs(e) for _,r,e in rows)
    print('residual ratio extrema',min(r for _,r,e in rows),max(r for _,r,e in rows),'E pp',lim)
    for ax,arm,title in zip([a,b],['energy','balance'],['(a)  势能项','(b)  平衡项']):
        vv=np.array([(r,e) for m,r,e in rows if m==arm]);v=vv[:,0];y=vv[:,1];conflict=(v<1)&(y>0)
        for ind,c in [(~conflict,blue),(conflict,red)]:
            ax.scatter(v[ind],y[ind],s=7,c=c,lw=0,alpha=.52)
        ax.axvline(1,c=black,lw=.7);ax.axhline(0,c=black,lw=.7)
        ax.set_xlabel('残差倍数之比');label(ax,title,-.32)
        ax.text(.23,.97,'残差减小而误差增大\n%d / 720'%conflict.sum(),va='top',color=red,fontsize=8.8,transform=ax.transAxes)
        ax.set_xlim(0,5.1);ax.set_xticks([0,1,2,3,4,5])
        ax.set_ylim(min(e for _,r,e in rows)-lim*.07,lim*1.26)
    a.set_ylabel('综合误差增量（百分点）')
    save(fig,'penalty')
def tangent():
    fig,(a,b)=plt.subplots(1,2,figsize=(6.0,2.10));fig.subplots_adjust(wspace=.44)
    v=read(R/'dev/tangent.csv')
    for ax,k,title in [(a,'ratio','(a)  方向导数范数比'),(b,'cos','(b)  方向余弦')]:
        for j,q in enumerate(Q):
            y=np.array([float(z[k]) for z in v if z['channel']==q])
            dx=np.linspace(-.24,.24,len(y));np.random.default_rng(300+j).shuffle(dx)
            ax.scatter(j+dx,y,c=blue,s=12,lw=.24,ec='white',alpha=.8)
            ax.plot([j-.31,j+.31],[np.median(y)]*2,c=red,lw=1.6)
        if k=='ratio':
            ax.set_yscale('log');ax.axhline(1,c=gray,ls='--',lw=.8);ax.set_ylabel('预测范数 / 有限元范数')
        else:
            ax.axhline(0,c=gray,lw=.8);ax.set_ylim(-1,1);ax.set_ylabel('方向余弦')
        ax.set_xticks([0,1,2],['位移','轴力','反力']);base(ax);label(ax,title,-.21)
    save(fig,'tangent')
def cost():
    v=read(S/'06/cost_063/cost_grid.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(5.95,2.05));fig.subplots_adjust(wspace=.28)
    for ax,key,title in [(a,'cold_median_ms','(a)  新结构'),(b,'fixed_median_ms','(b)  固定结构')]:
        for j,m in enumerate(['lu','direct','hard','potential']):
            pairs=[subrow(v,method=m,work='all',route=u) for u in ['full','basis']]
            z=[float(r[key]) for r in pairs]
            for k,x in enumerate(z):
                y=j+(.17 if k else -.17)
                ax.barh(y,x,height=.30,color=(blue,cyan)[k])
                ax.text(x+2,y,'%.1f'%x,va='center',fontsize=8.6)
        ax.set_yticks(range(4),['稀疏 LU','直接预测','硬恢复','势能项'] if ax is a else [])
        ax.set_xlim(0,173 if ax is a else 147);ax.set_ylim(3.48,-.48);ax.set_xlabel('单次请求时间（ms）')
        ax.set_xticks([0,40,80,120,160] if ax is a else [0,40,80,120]);label(ax,title,-.31);base(ax,'x')
    fig.legend(handles=[Rectangle((0,0),1,1,fc=c,label=s) for c,s in zip([blue,cyan],['直接计算 30 个组合','计算 8 个基本工况后叠加'])],loc='upper center',bbox_to_anchor=(.5,1.14),ncol=2)
    save(fig,'cost')
if __name__=='__main__':wind();scale();field();penalties();tangent();cost()
