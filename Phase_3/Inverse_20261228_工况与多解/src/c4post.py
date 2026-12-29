"""Cross-check sealed C4 decisions by portable NumPy and reassembly of the damaged stiffness."""
from c4grade import observe,truth,hash_input,heldout,held_three
from joint3 import *
def inspect(z,cfg,folder,sc):
 o=npz(folder/(sc+'_test.npz'))
 y,b=observe(z,cfg,sc,'test')
 assert hash_input(y,b)==o.digest
 h=heldout(z);t=truth(z,cfg,sc,'test');U,N=held_three(z,h,t)
 report=[]
 for j,label in enumerate(cfg['forms']):
  locs=np.flatnonzero(t.typ==j)
  examples={'first':locs[0],'largest_set':locs[o.size[locs].argmax()]}
  for reason,i in examples.items():
   c=template(9);c['records']=dict(zip(z.b.names,b[i]));c['delta_um']=y[i].reshape(8,9,3)*z.sd*1.e6
   result=infer4(c,z=z)
   e=abs(result['best']['score']-o.value[i]);r=abs(result['r2']-o.r2[i])
   assert result['n_kept']==o.size[i] and result['alarm']==o.alarm[i] and result['model_mismatch']==o.flag[i]
   assert result['best']['members1']==(z.catalog[o.win[i],:z.card[o.win[i]]]+1).tolist()
   assert [a['member1']for a in result['common']]==(z.catalog[o.win[i]][o.common[i]]+1).tolist()
   assert [a['member1']for a in result['width_only']]==(z.catalog[o.win[i]][o.mask[i]]+1).tolist()
   assert [a['member1']for a in result['proposal']]==([]if o.flag[i]else(z.catalog[o.win[i]][o.mask[i]]+1).tolist())
   assert [result['auxiliary_flags'][k]for k in ['load','temperature','support']]==o.marked[i].tolist()
   gap=max([abs(a['d_apply']-v)for a,v in zip(result['width_only'],o.trusted[i][o.mask[i]])]+[0.])
   W=np.stack([o.lo[i][o.common[i]],o.hi[i][o.common[i]]],axis=1)
   if len(W):gap=max(gap,abs(W-np.array([s['envelope']for s in result['common']])).max())
   mask=t.I[i]<z.m;u,n=direct(z,h.F,t.I[i,mask],t.d[i,mask])
   ue=abs((u-h.U)[z.z]*1.e6-U[i]).max();ne=abs(np.take_along_axis(n-h.N,h.keys,axis=0)-N[i]).max()
   assert max(e,r,gap,ue,ne)<1.e-5
   report.append(dict(p=9,scenario=sc,form=label,row0=i,reason=reason,n_kept=result['n_kept'],diff_score=e,diff_r2=r,diff_d=gap,err_um=ue,err_N=ne,ok=1))
 return report
if __name__=='__main__':
 cfg=J(L/'C4.json');folder=R/'observed/C4';r=J(K/'C4_动作摘要.json')
 assert r['plan']==digest(L/'C4.json') and J(rule_file('C4_rules.json'))==J(folder/'rule.json')
 checkdir(folder,r['actions'])
 z=prepare3(9);out=[]
 for sc in cfg['conditions']:
  out+=inspect(z,cfg,folder,sc);print(sc,len(out),flush=True)
 tab(K/'C4_接口与换载.csv',out)
