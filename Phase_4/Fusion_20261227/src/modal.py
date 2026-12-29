"""Response-triggered band feature. No FRF scaling, no unique pole assumption."""
from common import *
from scipy.signal import find_peaks
from itertools import product
# order of replaceable bars 10,16,28. Negative codes strictly mark unknown levels.
state={1:[[0,0,0],[0,3,0],[0,3,6],[0,0,6],[0,0,5],[3,0,0]],
 2:[[0,0,0],[0,2,0],[0,3,0],[5,0,0],[6,0,0],[5,2,0],[6,3,0]],
 3:[[0,0,0],[0,3,0],[6,3,0],[6,0,0],[3,0,0],[3,6,0],[3,0,3],[0,6,0]],
 4:[[0,0,0],[3,0,0],[-1,0,-1],[-1,-1,-1],[-2,0,0],[-2,0,-2],[-2,-2,-2]]}
def library():
    path=DS/'data/damage_modal_results_remapped'
    lib={}
    for r in read(DS/'data/case_manifest.csv'):
        k=tuple(int(r['state_m'+v])for v in ('10','16','28'))
        i=int(r['case_id']);assert i==k[0]*49+k[1]*7+k[2]+1
        rows=read(path/f'case_{i}_remapped.csv');assert len(rows)==10
        assert [int(y['exp_node']) for y in rows]==[18,14,10,6,2]*2
        assert all(int(y['case_id'])==i and tuple(int(y['state_m'+v])for v in ('10','16','28'))==k for y in rows)
        lib[k]=float(rows[0]['freq_Hz']),np.array([float(y['UZ_norm']) for y in rows[:5]])
    assert len(lib)==343
    return lib
def feature(y,at,start=.08,T=2.,nfft=16384):
    k=round((at+start)*512);n=round(T*512)
    t=y[:,k:k+n];assert t.shape==(len(y),n) and len(y) in (4,5)
    z=np.fft.rfft((t-t.mean(axis=1,keepdims=True))*np.hanning(n),n=nfft)
    f=np.fft.rfftfreq(nfft,1/512);sel=(f>=35)&(f<=48)
    z=z[:,sel];f=f[sel];p=np.sum(abs(z)**2,axis=0)
    i=p.argmax()
    r=np.log(p[i-1:i+2]);delta=.5*(r[0]-r[2])/(r[0]-2*r[1]+r[2]) if 0<i<len(f)-1 else 0.
    u=z[:,i]/np.linalg.norm(z[:,i]);u=u*np.exp(-1j*np.angle(u.sum()))
    pk=find_peaks(p,distance=int(.7/(f[1]-f[0])))[0]
    rival=np.max(p[pk[pk!=i]],initial=0)/p[i]
    return f[i]+delta*(f[1]-f[0]),u,rival
def main():
    A=np.load(W/'raw.npy',mmap_mode='r')
    hits=read(R/'impact_diagnostics.csv')
    meta=read(DS/'data/modal_identification_result.csv')
    lib=library();f0,u0=lib[(0,0,0)]
    fr={k:f/f0-1 for k,(f,u) in lib.items()}
    lab=[];cond=[];inst={}
    vs=['peak_Hz','short_Hz','late_Hz','archived_Hz']
    for row,x,old in zip(hits,A,meta):
        g,j,c,r=map(int,[row[k]for k in ('group','test','condition','rep')])
        assert old['group']==f'z{g}' and int(old['test'])==j and int(old['hit'])==r
        a=float(row['At']);force=float(row['Ft'])
        f,u,rival=feature(x[:5],a)
        fs=feature(x[:5],a,.08,1.25)[0]
        fl=feature(x[:5],a,.4,2.)[0]
        mac=lambda phi:abs(u.conj()@phi)**2/np.sum(phi**2)
        lab.append(dict(group=g,condition=c,test=j,rep=r,source_label=old['condition'],t_resp=a,t_force=force,lag_s=force-a,flag_quarter=int(abs(force-a)>.25),peak_Hz=f,short_Hz=fs,late_Hz=fl,late_boundary=int(fl in [35.,48.]),archived_Hz=float(old['M1_freq_Hz']),mac_FE0=mac(u0),mac_reverse=mac(u0[::-1]),rival_power=rival,**{f'phi{i+1}':v for i,v in enumerate(u.real)}))
    save('modal_hits.csv',lab)
    for g,cs in state.items():
        for j,d in enumerate(cs,1):
            a=[q for q in lab if q['group']==g and q['condition']==j]
            assert len({q['source_label'] for q in a})==1
            med={s:np.median([q[s] for q in a]) for s in vs}
            inst[g,j]=med
            if j==1:base=med
            keys=list(product(*[range(1,4) if s==-1 else range(4,7) if s==-2 else [s] for s in d]))
            hz=np.array([base['peak_Hz']*(1+fr[k]) for k in keys])
            z=np.array([q['peak_Hz'] for q in a])
            nearest=min(fr,key=lambda k:abs(base['peak_Hz']*(1+fr[k])-med['peak_Hz']))
            loc=lambda d:tuple(np.flatnonzero(d))
            kind=lambda d:tuple('H' if i==0 else 'B' if (i in (1,2,3,-1)) else 'S' for i in d)
            cond.append(dict(group=g,condition=j,name=a[0]['source_label'],n=len(a),state='|'.join(map(str,d)),**med,range_Hz=np.ptp(z),df=med['peak_Hz']-base['peak_Hz'],FE_min=hz.min(),FE_max=hz.max(),outside_Hz=max(hz.min()-np.median(z),np.median(z)-hz.max(),0),global_outside=int(not min(fr.values())<=med['peak_Hz']/base['peak_Hz']-1<=max(fr.values())),blind='|'.join(map(str,nearest)),blind_location=int(loc(d)==loc(nearest)),blind_type=int(kind(d)==kind(nearest)),blind_set_size=sum(abs(base['peak_Hz']*(1+r)-med['peak_Hz'])<.25 for r in fr.values())))
    save('modal_conditions.csv',cond)
    rows=[]
    for g,a,b,ab in [(1,2,4,3),(2,2,4,6),(2,3,5,7),(3,2,4,3),(3,5,8,6)]:
        for s in vs:
            h,fa,fb,fab=(inst[g,j][s] for j in [1,a,b,ab])
            ra,rb,rab=(fr[tuple(state[g][j-1])] for j in [a,b,ab])
            corr=h*(rab-ra-rb)
            y=fa+fb-h
            out=dict(group=g,c1=a,c2=b,comb=ab,feature=s,healthy=h,meas=fab,null_pred=h,FE_pred=h*(1+rab),add_pred=y,hybrid_pred=y+corr,obs_interaction=fab-y,FE_interaction=corr)
            for m in ['null','FE','add','hybrid']:out[m+'_ae']=abs(out[m+'_pred']-fab)
            rows.append(out)
    save('factorial.csv',rows)
    agg=[]
    for s in vs:
        x=[q for q in rows if q['feature']==s]
        agg.append(dict(feature=s,**{m+'_mae':np.mean([v[m+'_ae'] for v in x])for m in ['null','FE','add','hybrid']}))
    save('factorial_summary.csv',agg)
    h=[v for v in cond if v['condition']==1];d=[v for v in cond if v['condition']!=1]
    exact=[v for v in d if '-' not in v['state']]
    a=dict(n=len(lab),n_cond=len(cond),lag=sum(v['flag_quarter'] for v in lab),lag_01=sum(int(abs(v['lag_s'])>.1) for v in lab),lag_05=sum(int(abs(v['lag_s'])>.5) for v in lab),n_repeat_spread_gt05=sum(int(v['range_Hz']>.5) for v in cond),health_range=np.ptp([v['peak_Hz'] for v in h]),n_nearby_peaks=sum(int(v['rival_power']>.25) for v in lab),mac=np.percentile([v['mac_FE0'] for v in lab],[5,50,95]),window_sens=np.percentile([abs(v['peak_Hz']-v['late_Hz']) for v in lab],[50,90,100]),FE_hz=f0,FE_rel_range=[min(fr.values()),max(fr.values())],FE_1rel_range=[min(v for k,v in fr.items() if np.count_nonzero(k)==1),max(v for k,v in fr.items() if np.count_nonzero(k)==1)],range_out=sum(v['global_outside'] for v in d),blind_location=sum(v['blind_location'] for v in d),blind_type=sum(v['blind_type']for v in d),n_exact=len(exact),MAE_exact_FE=np.mean([v['outside_Hz']for v in exact]),MAE_exact_null=np.mean([abs(v['df'])for v in exact]),links={'10':'5-7','16':'8-10','28':'14-16'},note='groupwise healthy reference. Relative primary band only. z1 mm mapped to thickness as a scenario. z4 unknown levels are not assigned.')
    report('modal_summary.json',a);print(a,agg)
    for v in cond:print(v['group'],v['condition'],v['state'],*(round(v[s],3) for s in ['peak_Hz','df','range_Hz','outside_Hz']))
if __name__=='__main__':main()
