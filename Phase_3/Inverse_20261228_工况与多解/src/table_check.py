"""Independent cell-by-cell consistency check for datasets included in the chapter."""
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP,ROUND_FLOOR,ROUND_CEILING
import re,json,hashlib,csv
D=Path(__file__).resolve().parents[1];K=D/'核查';T=D/'结果';L=D/'plans';leg=D/'input/legacy'
def txt(p):return p.read_text(encoding='utf-8-sig')
def rows(p):
 with p.open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def read(k):return rows(T/(k+'.csv'))
def one(name,**kw):
 a=[r for r in read(name)if all(r[j]==str(v)for j,v in kw.items())];assert len(a)==1,(name,kw);return a[0]
def fmt(x,d=2,m=1,rounding=ROUND_HALF_UP):
 return str((Decimal(str(x))*m).quantize(Decimal(1).scaleb(-d),rounding))
def pc(x):return fmt(x,2,100)
def ratio(u,n):return pc(Decimal(str(u))/Decimal(str(n)))
def norm(x):return re.sub(r'[\s<~]','',str(x))
def run():
 data={};cells=[];seen=set()
 for f in sorted((D/'章节源稿').glob('*.txt')):
  name=None
  for s in txt(f).splitlines():
   if s.startswith('!t '):
    name=s.split('|')[0][3:];assert name not in data;data[name]=[]
   if s.startswith('|'):data[name].append(list(map(norm,s.split('|')[1:])))
 assert len(data)==15
 def cell(k,i,j,r,s):
  if r is None:return
  x=data[k][i][j-1];p=norm(r)
  assert (k,i,j) not in seen;seen.add((k,i,j))
  cells.append(dict(table=k,data_row=i,col=j,printed=x,computed=p,source=s,match=int(x==p)))
 def put(k,i,v,s):
  assert len(data[k][i])==len(v),(k,i,v)
  for j,u in enumerate(v,1):cell(k,i,j,u,s)
 for a in rows(leg/'table_cells.csv'):
  key=a['table']
  if key not in data:continue
  assert a['ok']=='1'
  cell(key,int(a['data_row']),int(a['column']),a['computed'],'input/legacy/table_cells.csv → '+a['source'])
 for i,x in enumerate(read('Amin'),1):
  put('minimum',i,[None,x['p'],x['raw'],pc(x['ahi']),ratio(x['hits'],x['nd']),pc(x['lo']),pc(x['first'])],'Amin.csv '+x['key'])
 for i,g in enumerate([25,35,45,100],1):
  d=[one('Compare',g=g,compare='vs_'+s)for s in ('geo','sites','loads','joint')]
  assert len(set(x['p']for x in d))==1
  put('joint',i,['G'+str(g),d[0]['p'],*[ratio(x['hits'],x['nd'])for x in d],pc(d[-1]['lo'])],'Compare.csv G'+str(g))
  for name,k,n,b in [('force10','B5',None,[70,34,24,3][i-1])]:
   y=sorted([u for u in read(k)if u['g']==str(g)],key=lambda a:int(a['p']));x=next(v for v in y if int(v['all6']))
   prev=one(k,g=g,p=int(x['p'])-1)
   rely=[pc(x['high']),pc(x['low']),pc(prev['low'])]
   v=([int(float(x['P'])),y[0]['p'],x['p'],x['aux'],*rely]if k=='B2'else[x['p'],x['raw'],x['aux'],*rely,pc(one(k,g=g,p=b)['low'])])
   put(name,i,['G'+str(g)]+v,k+'.csv '+x['key'])
  if g!=100:
   q=one('B24_bound',g=g,k=8,eta='0.0')
   p0={25:60,35:24,45:20}[g]
   def cert(method,measure):
    items=[t for t in read('网架_联合指标复核')if t['key']==f'B24_G{g}_p{p0}_{method}'];assert len(items)==1
    return pc(items[0][measure])
   fixed=one('B29_schedule',key=f'B24_G{g}_p{p0}_gate')['necessary']
   put('grid',i,['G'+str(g),q['necessary']+'/'+fixed,p0,cert('full','D_lower'),*[cert('gate',v)for v in ['D_lower','joint_H_lower','joint_D_lower','H_upper']]],'B24_bound.csv + B29_schedule.csv + 网架_联合指标复核.csv G'+str(g))
 for i,v in enumerate(json.loads(txt(L/'A7.json'))['designs'],1):
  k=v['k'];a=[u for u in read('A7_power')if u['k']==str(k)]
  weak=min(min(float(u['D']),float(u['confirmed']))for u in a)
  put('each',i,[k,v['p'],len(set(v['stations1'])&set(v['load_nodes1'])),v['raw'],fmt(weak,3),
    fmt(max(v['alpha_upper'],v['confirmed_a']),3,100,ROUND_CEILING),fmt(min(v['lower'],v['confirmed_lower']),2,100,ROUND_FLOOR)],'plans/A7.json + A7_power.csv')
 for i,m in enumerate(['plain','project','measured','adapt','track'],1):
  vv=[]
  for sc in ['all','drift']:
   y=one('B',key='G35_plus',scenario=sc,method=m)
   vv.extend([ratio(y['fa'],y['nh']),ratio(y['hits'],y['nd'])])
  put('drift',i,[None,*vv],'B.csv G35_plus '+m)
 for j,g in enumerate([100,35]):
  for i,rule in enumerate(['nominal','best','unique','shared'],1):
   fn=f'C1_G{g}_policies';a=one(fn,strategy='active',truth='double',rule=rule)
   put('shared',4*j+i,['G'+str(g),None,a['wrote'],a['wrong'],ratio(a['exact'],a['n']),fmt(a['disp_RMSE_um'],4),fmt(a['force_RMSE_N'],3)],fn+' '+rule)
 for i,m in enumerate(['U','mean','four','G','Gfour','survey4'],1):
  a=[one('C2',mode=m,form=f)for f in ['H','K','bow','both']]
  put('bow',i,[None,*[ratio(y['target'],y['n'])for y in a]],'C2.csv '+m)

 miss=[]
 for k,v in data.items():
  for i,a in enumerate(v[1:],1):
   for j,txt0 in enumerate(a,1):
    if (k,i,j)not in seen and (j>1 and not(k=='shared'and j==2)):miss.append((k,i,j,txt0))
 assert not miss,miss
 out=K/'正文表格逐项复算.csv'
 with out.open('w',newline='',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,list(cells[0]));w.writeheader();w.writerows(cells)
 bad=[r for r in cells if not r['match']]
 print(len(data),'tables,',len(cells),'cells,',len(bad),'different')
 for u in bad[:10]:print(u)
 assert not bad
 a=rows(leg/'counts.csv')
 assert len(a)==30 and [sum(int(r[k])for r in a)for k in ['damage','health','broad_wrong','wrong_any_gain','wrong_any_conflict','wrong_flip']]==[60000,60000,2882,1577,1027,959]
if __name__=='__main__':run()
