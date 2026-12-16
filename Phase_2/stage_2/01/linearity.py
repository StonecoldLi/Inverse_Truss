"""Diagnostics only. FE special cases are checked in contract.py before training."""
from predict import *

@torch.no_grad()
def main():
    deterministic(CFG['seed'])
    sel=read("selection.json")
    data=load("T",seats=["s00_H","s13_H","s24_H"])
    rows=[]
    for arm in CFG['health_grid']+['range']:
        net,_=restore(arm,sel['locked'][arm],'cpu')
        net.double()
        for t,g in data.items():
            x=features(g,"cpu",torch.float64)
            def predict(force):
                return [v.numpy() for v in net(single(x,torch.from_numpy(force),torch.zeros_like(x["rigid"])))]
            D,L,wp,wm,yp,ym,sh,sf=g['F'][:8]
            full=g['F'][32]
            zero=0*full
            support=zero.copy()
            support[g['supports']]=137.*np.arange(1,g['supports'].sum()+1)
            d,w,base=predict(D),predict(wp),predict(full)
            true0=[np.zeros_like(v) for v in w]
            expected=[true0[0],true0[1],-support[g['supports']]]
            for case,a,b in (
                  ('zero',predict(zero),true0),('support',predict(support),expected),
                  ('reverse',predict(-full),[-v for v in base]),
                  ('fixed_D_plus',[y-z for y,z in zip(predict(D+wp),d)],w),
                  ('fixed_D_minus',[y-z for y,z in zip(predict(D-wp),d)],[-v for v in w]),
                  ('wind_identity',w,[a+b-c for a,b,c in zip(predict(yp),predict(ym),predict(wm))]),
                  ('snow_live',predict(sf),[1.2*v for v in predict(L)])):
                for q,p,ref in zip(Q,a,b):
                    err=relative(p,ref,q)
                    rows.append(dict(arm=arm,tag=t,case=case,channel=q,absolute=np.linalg.norm(p-ref),**err))
                    if net.flags['linear'] and case!='support':
                        need(err['rel']<=1e-10,'linear_path:'+arm+case+q)
    table('model_controls.csv',rows)

if __name__=='__main__': main()
