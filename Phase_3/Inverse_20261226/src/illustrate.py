"""Post-study illustrative raw-frame decomposition of a 622 paired counterexample.
No selection of the estimator or validation thresholds is made here.
"""
from bespoke import *
from pathlib import Path
sys.path.insert(0,str(DIR/'toolkit'))
from cautious import cautious
from average_frames import average,write
from inverse import fingerprint
from scipy.special import expit
def main():
    D=OUT/'runs/load_veto';g=25
    M=model(g)
    k=OUT/'illustrations'
    k.mkdir(exist_ok=False)
    z=get(D/f'truth/{g}.npz');h=get(D/f'actions/high_{g}.npz');b=get(D/f'actions/nominal_{g}.npz')
    inds=np.flatnonzero((z.st==1)&~b.alarm&h.p01&~h.p01_Q)
    i=int(inds[0]);_,c,r=list(configs(M,g))[-1]
    assert i==7 and r==8
    # Raw noise is reconstructed conditionally. Only the standardized difference
    # entered 622. The remaining orthogonal Gaussian directions are new.
    a=rng(622,36,g).standard_normal((i+1,2,len(c.rows)))[-1].ravel()
    comp=np.r_[np.full(r,-1.),np.full(r,1.)]/math.sqrt(2*r)
    q=rng(622,91,g,i).standard_normal((len(a),2*r))
    frames=(q+np.outer(a-q@comp,comp))*1.25
    x=readj(OUT/f'handoff/models/G{g}/model.json')
    cp=OUT/f'handoff/individual/G{g}/C'
    base=readt(cp/'raw_template.csv')
    cal=readj(cp/'calibration.json')
    mu=M.U[c.rows,:2].T.ravel()*1.e6
    summary=[]
    for name,scale,o in [('nominal',0.,b),('high',.001,h)]:
        v=frames+mu[:,None]
        v[:,r:]+=scale*mu[:,None]
        raw=[dict(w,value=u) for w,u in zip(base,v.ravel())]
        assert len(raw)==c.cost
        rows=average(raw)
        assert fingerprint(x,rows)==cal['fingerprint']
        s=k/f'G25_{name}'
        s.mkdir()
        dump(s/'model.json',x);dump(s/'calibration.json',cal)
        write(raw,s/'raw.csv');write(rows,s/'readings.csv')
        score=get(D/f'scores/{name}_{g}.npz')
        for check in (False,True):
            pred=cautious(x,rows,cal,.01,check_loads=check)
            flag=o.p01_Q[i] if check else o.p01[i]
            assert pred['alarm']==o.alarm[i] and (pred['write_member1'] or 0)==o.write[i]*flag
            assert abs(pred['d_write']-o.dwrite[i]*flag)<1.e-7
            data=dict(case=s.name,scale=1.+scale,check=check,alarm=int(pred['alarm']),decision=pred['decision'],
                      member1=pred['write_member1'],d_write=pred['d_write'],posterior_lower=pred['posterior_lower'],
                      Q=pred.get('load_check',{}).get('Q'),score=score.score[i])
            if check and name=='high':assert abs(float(data['Q'])-score.Q[i])<1.e-6
            print(data)
            summary.append(data)
    tab(k/'counterexample.csv',summary)
    dump(k/'evaluation_only.json',dict(graph=g,token=int(z.token[i]),index0=i,
         source='622, first healthy case satisfying nominal no-alarm, high p01 update, high p01_Q hold',
         qualifying=int(len(inds)),truth_member=None,d=0.,extra_noise_key=[20261226,622,91,g,i],draw='orthogonal Gaussian residuals conditional on archived standardized differences'))
if __name__=='__main__':main()

