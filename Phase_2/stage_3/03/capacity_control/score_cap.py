"""Evaluate B01W only on approved 02 development views. No refitting or selection."""
from cap_plan import *
from score03 import modes,valid_scores,case_rows,envelope
def weights():
    out=[]
    for s in seeds:
        path=str(P/f'runs/B01W_{s}');r=read(path+'.json')
        assert sha(path+'.npz')==r['weights_sha'] and r['fixed']==20000
        z=load(path+'.npz')
        assert int(z['step'])==20000 and r['plan_sha']==sha(P/'plan.json')
        assert z['w0'].shape==(200,42,53) and 'w5' not in z
        for m in modes:
            w=[z['w'+str(i)][r[m]//100-1].copy() for i in range(5)]
            out.append((dict(arm='B01W',seed=s,mode=m,step=r[m]),w))
    return out

def evaluate():
    assert len(rows(P/'learning.csv'))==600 and len(rows(P/'runs.csv'))==3
    model=weights()
    plan={r['key']:r for r in rows(S/'02/load_plan.csv') if r['part']=='dev'}
    original={(r['tag'],r['key']):float(r['b12']) for r in rows('far_bounds.csv') if r['actual']=='1'}
    env=[];combo=[];limits=[];failed=[]
    for t in dv:
        x=dev.inputs(t);ids=dev.ids(t);y=dev.targets(t)
        assert list(dev.keys(t))==evalkeys
        F=x['F'];Y=[y[q] for q in Q];G=graph(x)
        crit=np.argsort(-abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
        archive=dict(keys=evalkeys,member_ids=ids['member_ids'],critical_row0=crit)
        rs=[]
        for info,w in model:
            pred=prediction(x,G,F,w,local=False)
            valid=np.logical_and.reduce([np.isfinite(z).all(1) for z in pred])
            for j in np.flatnonzero(~valid):failed.append(dict(**meta(t),**info,key=evalkeys[j],reason='nonfinite'))
            a,signed=valid_scores(x,ids,F,Y,pred,crit,valid)
            archive['critical_'+info['mode']+'_'+str(info['seed'])]=signed
            if valid[:30].all():env.extend(envelope(t,info,Y[1],pred[1],archive))
            rs.extend(case_rows(t,info,plan,a,valid))
            for key in ('S350','S650','L_patch_1','L_patch_2'):
                j=evalkeys.index(key)
                if valid[j]:
                    b=original[t,key];e=a['N'][j]
                    assert e>=b-1e-9
                    limits.append(dict(tag=t,**info,key=key,N=e,bound=b,margin=e-b))
            for j in range(4):
                i=30+j
                if not valid[[0,i,50+j]].all():continue
                assert evalkeys[50+j]==winds[j] and evalkeys[i]=='CP_'+winds[j]
                check(F[0]+.52*F[50+j],F[i],t)
                recon=[p[0]+.52*p[50+j] for p in pred]
                row=dict(tag=t,**info,key=evalkeys[i],direct_FE=a['E'][i])
                for name,ref in [('self',pred),('sum_FE',Y)]:
                    e=[norm(z-b[i])/max(norm(b[i]),d) for z,b,d in zip(recon,ref,o.FLOOR)]
                    row.update({name+'_'+q:v for q,v in zip(Q,e)});row[name+'_E']=np.mean(e)
                assert row['self_E']<1e-10 and abs(row['sum_FE_E']-row['direct_FE'])<1e-10
                combo.append(row)
        assert len(rs)==486
        table(P/'scores'/(t+'.csv'),rs)
        pack(P/'fields'/(t+'.npz'),**archive)
        if dv.index(t)%5==4:print('scored',dv.index(t)+1,flush=True)
    for key,data in [('envelopes',env),('coefficient',combo),('bound_check',limits),('failures',failed)]:
        if data:table(P/(key+'.csv'),data)
    dump(P/'score_status.json',dict(eval=13500,aux=1080,failures=failed,models=9,independent_parents=len(dv)))
if __name__=='__main__':evaluate()

