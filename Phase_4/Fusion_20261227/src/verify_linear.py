"""Re-score corrected interpolation per trial without any FE solver.
All coefficients for the physical Gram matrices are archived in linear_trials.
"""
from pathlib import Path
import csv, numpy as np
def recount(R):
    def table(k):
        with (R/(k+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
    ref={}
    for key in ['amplitude_runs','amplitude_transfer']:
        for row in table(key):
            if row['scheme']!='linear':continue
            name='G35_'+row['grid']+'_'+row['seed'] if row['graph']=='G35'else row['graph']
            ref[name,row['group'],row['policy']]=row
    assert len(ref)==340
    checked=0;n=0;worse={}
    for path in sorted((R/'linear_trials').glob('*.npz')):
        tag=path.stem
        bucket='_'.join(tag.split('_')[:2])if tag.startswith('G35')else 'dev'
        if bucket not in worse:worse[bucket]={}
        with np.load(path)as z:t={k:z[k]for k in z.files}
        j=t['target_index'];k=t['mechanism'];m=t['screened_row'];i=t['tested_index']
        truth=t['held_truth_mm'];xy=t['norm2'];dot=t['cross'];steps=t['actions']
        assert truth.shape==(len(k),3) and steps.shape==(len(m),5,3)
        assert np.all(m[1:]>m[:-1])and len(t['ids'])==len(xy)
        assert len(np.unique(t['ids']))==len(xy)
        assert np.all(xy>=0)and np.max(dot*dot-xy[j[m]]*xy[i])<1.e-7*max(1.,np.max(xy)**2)
        n+=len(j)
        good=i==j[m]
        for ix,policy in enumerate(t['policies']):
            code=t['hard_code']if policy=='hard'else t['selective_code']
            a=steps[:,ix];flag=np.max(abs(a),axis=1)>1e-12
            named=code>0
            wrong=named&((code!=k[m])|~good)
            bound=2 if policy=='keep0'else 0
            l=t['bounds'][:,bound];h=t['bounds'][:,bound+1]
            assert np.all(l<=h)
            covered=good&np.all((truth[m]>=l-1e-9)&(truth[m]<=h+1e-9),axis=1)
            if policy in ('guard','keep0'):
                for endpoint in [l,h]:
                    assert np.max(abs(endpoint-a)-abs(endpoint))<1e-10
                mean=steps[:,list(t['policies']).index('mean')]
                au=np.clip(np.divide(2*np.minimum(mean*l,mean*h),mean*mean,out=np.ones_like(mean),where=mean!=0),0,1).min(1)
                assert np.max(abs(a-au[:,None]*mean))<1e-12
            before=truth[:,:,None]**2*xy[j,None,:]
            # For each field and load, expand ||T_j x_j - T_i step||^2 / n.
            after=before.copy()
            after[m]+=a[:,:,None]**2*xy[i,None,:]-2*(a*truth[m])[:,:,None]*dot[:,None,:]
            x=np.sqrt(np.maximum(before,0));y=np.sqrt(np.maximum(after,0))
            if policy in ('guard','keep0')and covered.any():
                assert np.max((y-x)[m][covered])<1e-5
            for key,q in [('M',k==1),('B',k==2),('BM',k==3),('B+BM',k>1)]:
                r=ref.pop((tag,key,policy));checked+=1;m0=q[m]
                c=dict(n=int(q.sum()),named=(named&m0).sum(),wrong=(wrong&m0).sum(),applied=(flag&m0).sum(),covered=(flag&m0&covered).sum(),misplaced=(m0&flag&~good).sum())
                for z,count in c.items():assert int(r[z])==count,(tag,key,policy,z)
                for pos,unit in enumerate(('U','N')):
                    b=x[q,:,pos];s=y[q,:,pos]
                    assert abs(b.mean()-float(r[unit+'_before']))<1e-8
                    assert abs(s.mean()-float(r[unit+'_after']))<1e-8
                    bad=s.mean(1)>b.mean(1)+1e-7
                    assert int(bad.sum())==int(r[unit+'_worse'])
                    assert int(((s-b)>1e-7).any(1).sum())==int(r[unit+'_any_worse'])
                    assert abs((s-b).max()-float(r[unit+'_max_increase']))<1e-8
                    if key=='B+BM' and policy in ('mean','guard'):
                        metric=unit+'_'+str(policy)
                        worse[bucket][metric]=worse[bucket].get(metric,0)+int(bad.sum())
    assert not ref and n==214272
    return dict(input_scenarios=n,table_rows=checked,increases=worse)
if __name__=='__main__':print(recount(Path(__file__).resolve().parents[1]/'results'))

