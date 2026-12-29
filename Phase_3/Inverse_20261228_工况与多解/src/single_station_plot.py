"""Recreate the 75-member paired summary and the matched nominal load comparison figure."""
from pathlib import Path
import argparse,csv
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'附录/单站换载核查'
def rows(f):
 with f.open(encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
def compile_data(data):
 def gather(name):return rows(data/(name+'.csv'))
 pts={(int(x['member1']),x['method']):x for x in gather('paired') if x['scope']=='member'}
 obs={(int(x['member1']),x['method']):x for x in gather('conditional') if x['scope']=='member'}
 diag={(int(x['member1']),x['method']):x for x in gather('diagnostic')}
 assert len(pts)==225 and len(obs)==450 and len(diag)==300
 return pts,obs,diag
def publish(data,save):
 pts,obs,diag=compile_data(data)
 out=[];pct=lambda x:f'{float(x)*100:.6f}'
 for i in range(1,76):
  label=pts[i,'I']
  r={'杆号':i,'杆类':{'upper_chord':'上弦','lower_chord':'下弦','web':'腹杆'}[label['role']],'每杆例数':int(label['n'])}
  for key,s in zip('IRU',['独立','相关重标','相关未重标_误警超限']):
   u=pts[i,key];a=obs[i,key+'4'];b=obs[i,key+'8']
   assert int(u['gain'])-int(u['loss'])==int(b['success'])-int(a['success'])
   for nm,x in [('四载',a),('八载',b)]:
    z=s+'_'+nm
    r[z+'命中率_%']=pct(x['rate']);r[z+'下限_%']=pct(x['lo']);r[z+'上限_%']=pct(x['hi'])
    r[z+'未报警数']=int(x['no_alarm']);r[z+'报警漏列数']=int(x['not_listed'])
   r[s+'_八载新增命中数']=int(u['gain']);r[s+'_八载丢失命中数']=int(u['loss'])
   for nm,x in [('差','delta'),('差下限','delta_lo'),('差上限','delta_hi')]:r[s+'_'+nm+'_百分点']=pct(u[x])
   r[s+'_八载相对四载']={'gain':'提高','loss':'下降','undecided':'区间含零'}[u['comparison']]
  for key,name in [('I4','四载'),('I8','八载')]:
   d=diag[i,key]
   for fi,nm in [('signal_norm','健康距离'),('near_member1','最近另杆号'),('near_damage','最近另杆折减率_%'),('separation','最近另杆距离')]:
    r['独立_折减17.5%_'+name+nm]=pct(d[fi])if fi=='near_damage'else (int(d[fi])if fi=='near_member1'else f'{float(d[fi]):.6f}')
  out.append(r)
 save.mkdir(exist_ok=True,parents=True)
 with (save/'逐杆对照.csv').open('w',encoding='utf-8-sig',newline='')as fp:
  cw=csv.DictWriter(fp,fieldnames=list(out[0]));cw.writeheader();cw.writerows(out)
 return [pts[i,'I']for i in range(1,76)]
def plot(data,folder):
 import matplotlib as mpl
 mpl.use('Agg')
 from matplotlib import pyplot as plt,font_manager
 from matplotlib.patches import Patch
 import numpy as np
 fonts={x.name for x in font_manager.fontManager.ttflist}
 cn=next(x for x in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei')if x in fonts)
 mpl.rcParams.update({'font.family':cn,'font.size':8.5,'axes.unicode_minus':False,'svg.fonttype':'path','svg.hashsalt':'G100station12'})
 navy='#16374b';teal='#00766c';orange='#b24b21';gray='#a1adb6';colors={'gain':teal,'loss':orange,'undecided':gray}
 fig,ax=plt.subplots(figsize=(162/25.4,58.5/25.4),dpi=150)
 fig.subplots_adjust(left=.095,right=.984,bottom=.205,top=.818)
 x=np.arange(1,76)
 val,lo,hi=[100*np.array([float(v[k])for v in data])for k in ('delta','delta_lo','delta_hi')]
 assert np.all(lo<=val)and np.all(val<=hi)
 ax.set_xlim(.25,75.75);ax.set_ylim(-36.5,61)
 for y in [-20,0,20,40,60]:ax.axhline(y,c=navy if y==0 else '#d4dfe3',lw=.65 if y==0 else .45,zorder=1)
 for a,b,name in [(.5,6.5,'上弦'),(6.5,18.5,'下弦'),(18.5,75.5,'腹杆')]:
  if b<75:ax.axvline(b,c='#8497a3',lw=.55,ls=(0,(3,2)),zorder=1)
  ax.text((a+b)/2,49 if b<75 else 52,name if b<75 else '',fontsize=8,color=navy,ha='center',va='center')
 ax.text(22,49,'腹杆',fontsize=8,color=navy,ha='center',va='center')
 code=[v['comparison']for v in data]
 ax.bar(x,val,width=.78,color=[colors[t]for t in code],zorder=2,linewidth=0)
 ax.vlines(x,lo,hi,color=navy,lw=.60,zorder=3)
 for i in (34,38,52,61):
  t=val[i-1];a=hi[i-1]if t>0 else lo[i-1]
  if i==38:
   ax.annotate('38',xy=(38,a+1),xytext=(40,34),fontsize=7.5,ha='left',va='bottom',color=navy,arrowprops={'arrowstyle':'-','lw':.6,'color':navy})
  elif i in (52,61):
   label=f'{i}   {t:+.2f}'
   ax.text(i+1.4,a+(-2 if t>0 else .5),label,fontsize=8,weight='bold',ha='left',va='center',color=colors[code[i-1]])
  else:ax.text(i-1.1,a+1,str(i),ha='right',va='center',fontsize=7.5,color=navy)
 ax.set_xticks([1,6,12,18,25,30,35,40,45,50,55,60,65,70,75])
 ax.set_yticks([-20,0,20,40,60]);ax.tick_params(axis='both',colors=navy,length=1.8,width=.5,labelsize=7.6,pad=2)
 ax.set_xlabel('杆号',color=navy,labelpad=.5)
 for edge,sp in ax.spines.items():
  sp.set_visible(edge in ('bottom','left'));sp.set_color(navy);sp.set_linewidth(.6)
 fig.text(.036,.934,'八载与四载的命中率之差（百分点）',ha='left',va='center',fontsize=8.5,color=navy)
 fig.legend(handles=[Patch(color=colors[k],lw=0,label=nm+' '+str(code.count(k)))for k,nm in [('gain','提高'),('loss','下降'),('undecided','区间含零')]],loc='center right',bbox_to_anchor=(.995,.937),frameon=False,fontsize=8,ncol=3,labelcolor=navy,handlelength=1,handletextpad=.4,columnspacing=1)
 folder.mkdir(exist_ok=True,parents=True)
 fig.savefig(folder/'single_station.png',dpi=450,facecolor='white',metadata={'Software':'Phase 3'})
 fig.savefig(folder/'single_station.svg',facecolor='white',metadata={'Date':None})
 plt.close(fig)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('--tables',type=Path,default=BASE/'输出');a.add_argument('--out',type=Path,default=BASE);a.add_argument('--figures',type=Path,default=ROOT/'图件')
 s=a.parse_args();data=publish(s.tables,s.out);plot(data,s.figures);print(len(data),'members')
