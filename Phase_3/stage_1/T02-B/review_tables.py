"""Collect existing outcomes in a paired reader table. No candidate fitting."""
from run import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def main():
    def frame(file):return pd.read_csv(D/file,encoding='utf-8-sig',low_memory=False)
    a=frame('results.csv')
    k=['graph','points','noise','method']
    h=a[a.scope=='healthy'][k+['n','alarm','alarm_rate']].rename(columns=dict(n='health_n',alarm='false_alarm',alarm_rate='false_rate'))
    def merge(t,name):
        q=t[t.scope.isin(['primary','strong'])].drop(columns=['health_n'])
        first=k+['scope']+(['d'] if 'd' in q else [])+['n','alarm','hit','top_hit','top_hit_rate','health_n','false_alarm','false_rate','mae_on_hit','valid_rate','err05_rate','refusal','failed','p50_ms','p95_ms']
        v=q.merge(h,on=k,validate='many_to_one')
        need(len(v)==len(q),'health denominator')
        v[first+[c for c in v if c not in first]].sort_values(k+(['d'] if 'd' in q else ['scope'])).to_csv(D/name,index=False,encoding='utf-8-sig')
    merge(a,'by_rate_with_health.csv');merge(frame('by_scope.csv'),'main.csv')
    s=frame('main.csv')
    methods=['A','random','repeat','pick']
    colors=['#2f455e','#8b99a9','#4584a1','#c3531d']
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(13,6.4),gridspec_kw={'width_ratios':[1,1,1]})
    fig.subplots_adjust(left=.125,right=.96,bottom=.19,top=.75,hspace=.43,wspace=.27)
    fig.text(.033,.918,'一次补测对轻损定位和健康误警的影响',fontsize=19,color='#16344c',weight='bold')
    fig.text(.034,.853,'两档折减 10% 与 25% 等权  /  主噪声  /  C06 与 W+X  /  每杆每档 4 次配对试验',fontsize=11,color='#496175')
    for row,(g,n) in enumerate([('C2',8),('F1',12)]):
        q=s[(s.graph==g)&(s.scope=='primary')&(s.noise=='main')].set_index('method').loc[methods]
        for col,(key,num,title) in enumerate([('hit_rate','hit','唯一首选正确'),('top_hit_rate','top_hit','前三有效覆盖'),('false_rate','false_alarm','健康误警')]):
            ax=axes[row,col];v=q[key].to_numpy()*100
            if row==0:ax.set_title(title,pad=11,fontsize=12,color='#16344c')
            ax.set_axisbelow(True);ax.grid(axis='x',color='#e4ecf1',lw=.7)
            ax.barh(range(4),v,color=colors,height=.54)
            if col==2:ax.axvline(5,ls='--',color='#9d3722',lw=1)
            for y,(percent,count) in enumerate(zip(v,q[num])):
                ax.text(percent+.1,y,f'{percent:.2f}%  ({count})',va='center',fontsize=9,color='#16344c',bbox=dict(facecolor='white',pad=.05,edgecolor='none',alpha=.86))
            ax.set(ylim=(3.58,-.55),xlim=(0,7.55),xticks=[0,2,4,6],yticks=list(range(4)),yticklabels=['初测','随机补测','原位复测','主动补测'] if not col else [])
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
            ax.tick_params(length=0,labelsize=9,pad=6,colors='#344f65')
            for edge in ax.spines.values():edge.set_visible(False)
            if not col:ax.set_ylabel(f'{g}   {n} 点',labelpad=11,fontsize=12,color='#16344c')
    fig.text(.034,.076,'括号内为命中或误警次数。损伤分母为 C2 的 2,688 例、F1 的 3,456 例，包含未触发补测的案例。',fontsize=10,color='#344f65')
    fig.text(.034,.034,'每图另用 512 个健康重复检查误警。虚线为 5% 研究目标。各策略独立定阈，两张图均用于开发。',fontsize=10,color='#344f65')
    fig.savefig(D/'analysis/actions.png',dpi=135)
    fig.savefig(D/'analysis/actions.pdf')
    plt.close(fig)
    access=[]
    for p in sorted((D/'logs').glob('*.json')):
        v=obj(p);ev=read(p.with_suffix('.csv'));blocked=[a for a in ev if not int(a['allowed'])]
        need(all('/__pycache__/' in a['path'] and a['path'].endswith('.pyc') for a in blocked),'non-cache rejection')
        times=[row['num_threads'] for s in ('before','after') for row in v.get(s,[])]
        need(times and max(times)==min(times)==1,'thread logs')
        access.append(dict(log=p.name,phase=v['stage'],start=v['started'],finished=v['finished'],wall_s=v['wall_sec'],
                           peak_bytes=v['peak_bytes'],threads_before_after='1 / 1' if v.get('after') else '1 / -',status=int(v['ok']),opens=len(ev),blocked_cache=len(blocked),
                           recorded_writes=sum(int(a['write']) for a in ev),cmd=' '.join(v['cmd'])))
    table('validation/process.csv',access)
    print('main',len(s),'access',len(access),sum(t['opens'] for t in access),sum(t['blocked_cache'] for t in access))
if __name__=='__main__':main()
