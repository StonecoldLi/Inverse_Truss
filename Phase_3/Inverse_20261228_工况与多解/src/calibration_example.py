"""Numerical example only. Synthetic block-level repeatability and signal-independent reference offsets."""
from core import *
from calibration import read_blocks,report
def example():
 outdir=D/'示例/健康复测';outdir.mkdir(exist_ok=True,parents=True)
 header='channel,block,state,repeat1,value_um,reference_um\n'
 (outdir/'填写模板.csv').write_text(header,encoding='utf-8-sig')
 g=rng(2200);n=150;r=8;items=[];check=[]
 for c,sd,eta,bias in [('模拟A',1.25,0.,0.),('模拟B',1.25,.1,0.),('模拟C',1.375,.1,.35)]:
  u=g.standard_normal((n,2,1))*math.sqrt(eta)
  y=(u+math.sqrt(1-eta)*g.standard_normal((n,2,r)))*sd
  y[:,1]+=bias
  for j,a in enumerate(y):
   for k,q in enumerate(['healthy','current']):
    for i,b in enumerate(a[k]):items.append(dict(channel=c,block=j+1,state=q,repeat1=i+1,value_um=b+20,reference_um=20))
  # Alternative unrestricted covariance estimator for mean per-frame variance and within-block covariance.
  avg=sum(np.cov(z.T)for z in (y[:,0],y[:,1]))*.5
  corr=(avg.sum()-avg.trace())/((r-1)*avg.trace())
  check.append(dict(channel=c,sd=sd,eta=eta,bias=bias,expected_pair_sd=sd*math.sqrt(2*(1+7*eta)/8),
       sigma_cov=math.sqrt(avg.trace()/r),eta_cov=corr,paired=np.std((y[:,1]-y[:,0]).mean(1),ddof=1)))
 dest=outdir/'模拟复测.csv';tab(dest,items)
 a=report(read_blocks(dest),1.25,0.)
 for u,v in zip(check,a['results']):
  u['delta']=abs(u['paired']-v['pair_sd_um'])
  assert u['delta']<1.e-12
  # ANOVA estimate and direct trace estimates can differ slightly because W uses all blocks without centering repeat columns.
  assert abs(u['sigma_cov']-v['single_frame_sd_um'])<.04 and abs(u['eta_cov']-v['eta_raw'])<.04
  print(u['channel'],v['single_frame_sd_um'],v['eta_raw'],v['pair_sd_um'],v['notes'])
 dum(outdir/'模拟复测结果.json',a);tab(K/'读数标定核验.csv',check)
if __name__=='__main__':example()
