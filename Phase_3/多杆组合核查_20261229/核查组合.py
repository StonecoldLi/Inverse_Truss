"""Recount held-out location sets in the archived chapter 4 simulations. No refitting."""
from pathlib import Path
import os,sys,math,csv,itertools
from collections import Counter
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent/'Inverse_20261228_工况与多解'
sys.path.insert(0,str(ROOT/'src'))
os.environ.pop('P3_OUT',None)
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','P3_CPU']:os.environ[key]='3'
os.environ['P3_DEVICE']='cpu'
from core import np,rows,tab,L,R,T,K,digest,J,base_model,npz
from c3trial import truth,observe,hash_input,prepare3
import ccases,outsider
assert __debug__
checks=[]
def take(tag,fn,suffix=''):
 seal=J(K/(tag+suffix+'_动作摘要.json'))
 p=R/'observed'/tag/fn
 assert digest(L/(tag+'.json'))==seal['plan'] and digest(p)==seal['actions'][fn]
 checks.append({'试验':tag,'文件':fn,'SHA256':seal['actions'][fn]})
 return npz(p)
labels={'clean':'无扰','force':'力偏差','temp':'温变','support':'支座移动','all':'复合','drift':'复合含趋势'}
models={g:base_model(g) for g in [35,100]}
role={'upper_chord':'上弦','lower_chord':'下弦','web':'腹杆'}
def shape(g,key):
 z=models[g]; ends=[set(map(int,z.c[i])) for i in key]
 share=set.intersection(*ends)
 if len(key)==1:return '单杆'
 if share:return '全组共一节点'
 pairs=sum(bool(a&b) for a,b in itertools.combinations(ends,2))
 return ['互不共节点','两杆相接另有一杆分离','三杆成链','三杆成环'][pairs]
def typ(g,key):
 return '、'.join(sorted(role[models[g].role[i]] for i in key))
def keys(t,mask,m):
 return Counter(tuple(int(x) for x in a if x<m) for a in t.I[mask])
stats=[]; partitions=[]; triples={};hits=Counter();fitted=Counter()
def add(tag,g,k,v):
 assert all(len(a)==k and tuple(sorted(set(a)))==a for a in v)
 n=math.comb(len(models[g].c),k)
 stats.append({'试验或合并口径':tag,'结构':f'G{g}','损伤根数':k,'检验例数':sum(v.values()),'不同真值杆组':len(v),'全部可能杆组':n,'未覆盖杆组':n-len(v),'覆盖百分数':round(len(v)*100/n,4),'仅出现一次的杆组':sum(x==1 for x in v.values()),'单组最多出现次数':max(v.values())})
 print(tag,g,k,sum(v.values()),len(v),n,flush=True)
for tag in ['C4','C3']:
 cfg=J(L/(tag+'.json')); z=prepare3(9,build=False)
 table=rows(T/(tag+'.csv')); vs=[Counter() for _ in range(4)]
 for sc in cfg['conditions']:
  fn=sc+'_test.npz';o=take(tag,fn if tag=='C4' else 'p9/'+fn)
  t=truth(z,cfg,sc,'test')
  assert hash_input(*observe(z,cfg,sc,'test'))==o.digest
  success=o.alarm & (o.win==t.index)
  if tag=='C4':
   I=z.catalog[o.win]
   # Filtering must retain all members and no others. A larger winning set can also yield a correct subset.
   eq=(I[:,:,None]==t.I[:,None,:])&o.mask[:,:,None]
   full=(o.mask.sum(1)==t.typ)&(eq.any(2)==o.mask).all(1)&((abs(o.trusted-(t.d[:,None,:]*eq).sum(2))<=.0500000001)|~o.mask).all(1)
   row=next(x for x in rows(T/'C4_actions.csv') if x['scenario']==sc and x['form']=='triple' and x['policy']=='width')
   assert full[t.typ==3].sum()==int(row['tight'])
   hits.update(keys(t,success&(t.typ==3),75))
   fitted.update(keys(t,full&(t.typ==3),75))
  for k,form in enumerate(cfg['forms']):
   mask=t.typ==k
   a=next(r for r in table if r['scenario']==sc and r['form']==form and r.get('p','9')=='9')
   assert mask.sum()==int(a['n']) and (mask & (success if k else o.alarm)).sum()==int(a['target'])
   v=keys(t,mask,75);vs[k].update(v)
   if k==3:triples[tag+'_'+labels[sc]]=v
 for k in (1,2,3):add(tag+' 九站',100,k,vs[k])
 if tag=='C4':v4=vs
 else:v3=vs
for k in (1,2,3):add('C3与C4合并去重',100,k,v3[k]+v4[k])
tr=v3[3]+v4[3]
for g in [35,100]:
 z=ccases.basis(ccases.frozen(g,'lean'))
 p=J(L/'C1.json')
 t=ccases.cases(z,p,'test')
 y=take('C1',f'G{g}_test_Y.npz',f'_G{g}')
 assert np.array_equal(y.Y,ccases.observe(z,t,p,'test'))
 for k,txt in [(2,'一般双杆'),(3,'相似双杆')]:
  v=keys(t,t.typ==k,z.m)
  add('C1 '+txt,g,2,v)
  if k==2:gen=v
  else:hard=v
 add('C1 两类双杆合并去重',g,2,gen+hard)
 if g==35:
  tab(OUT/'G35_双杆组合.csv',({'杆1':a+1,'杆2':b+1,'杆类':typ(g,(a,b)),'关系':shape(g,(a,b)),'C1一般双杆例数':gen[a,b],'C1相似双杆例数':hard[a,b],'C1合计':gen[a,b]+hard[a,b]} for a,b in itertools.combinations(range(z.m),2)))
 else:
  tab(OUT/'G100_双杆组合.csv',({'杆1':a+1,'杆2':b+1,'杆类':typ(g,(a,b)),'关系':shape(g,(a,b)),'C1一般双杆例数':gen[a,b],'C1相似双杆例数':hard[a,b],'C3九站例数':v3[2][a,b],'C4九站例数':v4[2][a,b]} for a,b in itertools.combinations(range(z.m),2)))
p=J(L/'C1e.json')
t=outsider.truth3(z,p)
y=take('C1e','response.npz')
assert np.array_equal(y.Y,outsider.sensor(z,t,p))
v=keys(t,t.typ==4,z.m)
add('C1e 三杆真值限搜双杆',100,3,v)
add('C3、C4及C1e合并去重（含限搜双杆）',100,3,tr+v)
tab(OUT/'组合覆盖汇总.csv',stats)
tab(OUT/'已核对原始文件.csv',checks)
groups={}
def triple_rows():
 for a in itertools.combinations(range(75),3):
  sh=shape(100,a);ty=typ(100,a)
  for kind,x in [('连接关系',sh),('杆类',ty)]:
   val=groups.setdefault((kind,x),np.zeros(6,dtype=int))
   val+=np.array([1,v4[3][a]>0,v4[3][a],hits[a],fitted[a],tr[a]>0],dtype=int)
  yield {'杆1':a[0]+1,'杆2':a[1]+1,'杆3':a[2]+1,'杆类':ty,'关系':sh,'C4检验例数':v4[3][a],'C4报警且整组首选正确例数':hits[a],'C4限幅完整合格例数':fitted[a],'C3与C4合计例数':tr[a],**{k:c[a] for k,c in triples.items()},'C1e限搜两杆的三杆例数':v[a]}
tab(OUT/'G100_三杆组合.csv',triple_rows())
for (kind,x),(n,u,m,h,f,b) in sorted(groups.items()):
 partitions.append({'分类依据':kind,'组合类型':x,'理论组数':n,'C4不同真值杆组':u,'C4检验例数':m,'C4报警且整组首选正确例数':h,'C4限幅完整合格例数':f,'C3与C4不同真值杆组':b})
 print(partitions[-1])
tab(OUT/'G100_三杆按类型统计.csv',partitions)
for k in ['连接关系','杆类']:
 assert np.array_equal(np.sum([u for (t,x),u in groups.items() if t==k],axis=0),[67525,len(v4[3]),60000,sum(hits.values()),sum(fitted.values()),len(tr)])
print('All checks passed')
