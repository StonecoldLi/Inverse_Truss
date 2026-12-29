"""Portable C4. Cross-check nuisance records against sensor uncertainty, then propose bounded changes.
Reads C3_p9 measurements so the same frames can be used for C3 and C4. No truth inputs."""
from c4core import *
from three import template,unpack3,flags,read_csv
import argparse
def infer4(c,sets=False,z=None):
 p,y,b=unpack3(c)
 if p!=9:raise ValueError('C4 requires exactly the nine-station template.')
 z=prepare3(9)if z is None else z
 rule=J(rule_file('C4_rules.json'))
 if rule['config']!=digest(L/'C4.json'):raise ValueError('The protocol has changed. Recalibrate.')
 v=project3(z,y,b);f,d=score3(z,v,J(L/'C4.json')['loops'])
 i=int(f[0].argmax());win=np.asarray([i])
 cut=np.asarray(rule['cut']);ix=np.flatnonzero(f[0]+cut[z.card]>=f[0,i]-1.e-8)
 order=ix[np.argsort(-f[0,ix],kind='stable')];I=z.catalog[win];a=d[:,i]
 nominal=0 in ix;common=I<z.m
 for j,k in enumerate(I[0]):common[0,j]&=(z.catalog[ix]==k).any(1).all()
 h=action4(z,win,a,common,np.zeros(len(ix),int),ix,d[0,ix],rule['width'])
 def name(j):
  card=z.card[j]
  return dict(members1=(z.catalog[j,:card]+1).tolist(),dhat=d[0,j,:card].tolist(),score=f[0,j])
 e,theta=post(z,I,a,y,b);mismatch=bool(e[0]>z.limit)
 bounds=[];cand=[]
 for q in np.flatnonzero(common[0]):
  m=int(I[0,q]);v0=dict(member1=m+1,ends1=(z.b.M.c[m]+1).tolist(),role=z.b.M.role[m],d_hat=a[0,q],
                 envelope=[h['lo'][0,q],h['hi'][0,q]],width_ok=bool(h['mask'][0,q]))
  bounds.append(v0)
  if v0['width_ok']:cand.append(dict(**v0,d_apply=h['trusted'][0,q]))
 decision=('残差超限，请核对工况与模型，暂缓修正。'if mismatch else'无损解释尚未排除。'if nominal else
     '各组没有共有杆，应增加观测。'if not bounds else'幅值分歧过大，暂缓修正。'if not cand else
     '列出通过杆号、幅值和残差三项检查的试算建议，仍需换载核对。')
 info=dict(protocol='C4',input_scheme=c['scheme'],model=c['sha256'],n_evaluated=len(f[0]),n_kept=len(ix),alarm=not nominal,
   best=name(i),alternatives=[name(j)for j in order[:5]],threshold_by_size=cut.tolist(),width_by_size=rule['width'][1:],
   common=bounds,r2=e[0],limit=z.limit,model_mismatch=mismatch,auxiliary_flags=flags(b[0],z.b.names,z.b.tau,z.q),
   refitted=dict(zip(z.b.names,theta[0])),width_only=cand,proposal=[]if mismatch else cand,decision=decision,
   scope='G100 九站八载，限定零至三杆刚度折减。区间覆盖指给定工况和根数的同分布校准与新样本。没有单例或现场保证。',
   note='折减量用小数表示。d_hat 是首选解释的估值。d_apply 为限幅试算量。未改动输入模型。载次力、温度、支座标记仅根据工况差值。')
 if sets:info['retained']=[name(j) for j in order]
 return info
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__)
 s=a.add_mutually_exclusive_group(required=True);s.add_argument('--input',type=Path);s.add_argument('--template',action='store_true')
 a.add_argument('--out',type=Path,required=True);a.add_argument('--raw',type=Path);a.add_argument('--sets',action='store_true')
 p=a.parse_args()
 if p.out.exists():raise FileExistsError('Use a new output file.')
 if p.template:
  assert not p.raw and not p.sets
  res=template(9)
 else:
  c=J(p.input);res=infer4(read_csv(c,p.raw)if p.raw else c,p.sets)
 dum(p.out,res);print(p.out.name,res.get('decision','template'))

