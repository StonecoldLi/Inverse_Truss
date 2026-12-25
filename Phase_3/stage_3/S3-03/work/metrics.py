"""Historical cases. Rates on each population before graph averaging."""
from archive import *
from scipy.stats import beta

MIX=(.1,1,5,10)
TOL=1.e-5
def cp(k,n):
    return (0 if not k else beta.ppf(.025,k,n-k+1),1 if k==n else beta.ppf(.975,k+1,n-k))
def mix(r,p):
    return p/100*r['H4_D']+(1-p/100)*r['H4_H']
def mean(x):
    return float(np.mean(x)) if len(x) else None
def perc(x):
    return float(np.quantile(x,.95)) if len(x) else None
def frac(k,n):
    return k/n if n else None

def classify(a,j):
    ids=a['ids'][:,j]
    issue=a['issued'][:,j]
    alarm=a['alarm'][:,j]
    elig=a['eligible'][:,j]
    t=a['t']
    D=t>=0
    leader=ids[:,0]
    right=D&(t==leader)&elig&alarm
    pre=D&(ids==t[:,None]).any(axis=1)
    hit=D&(issue==t[:,None]).any(axis=1)
    size=(issue>=0).sum(axis=1)
    need(np.array_equal(issue,np.where(alarm[:,None],ids,-1)) and
         np.array_equal(hit,alarm&pre) and not (right&~hit).any(),'alarm/list mismatch')
    flags=[]
    for k,q in enumerate(QS):
        w=a['write'][:,j,k]
        expected=alarm&elig&(a['score'][:,j]>a['tau'][j,k]) if k<7 else np.zeros_like(alarm)
        need(np.array_equal(w,expected) and not (w&(issue[:,0]<0)).any(),'invalid write')
        out=np.where(w,np.where(D,np.where(right,'C','W'),'H'),np.where(alarm,'R','N'))
        flags.append(out)
    return dict(D=D,pre=pre,hit=hit,right=right,size=size,alarm=alarm,elig=elig,codes=np.stack(flags,axis=1))

def action_rows(a,j,b,writer):
    if j==0:
        writer.writerow('design file_row0 error_row0 g kind true0 d score pre0 issued0 point eligible alarm pre_hit R3 R1 q4 q2 q1 q0_5 q0_2 q0_1 q0_05 never H4_ref H4_4 L1_4 n0 n1_4'.split())
    def ids(seq):
        return '|'.join(str(i) for i in seq if i>=0)
    for m in range(N*2):
        D=m>=N
        writer.writerow([LAYOUTS[j],m+N,m,a['g'][m],'D' if D else 'H',a['t'][m],a['d'][m],
            a['score'][m,j],ids(a['ids'][m,j]),ids(a['issued'][m,j]),a['point'][m,j],
            int(b['elig'][m]),int(b['alarm'][m]),*[int(b[x][m]) if D else '' for x in ('pre','hit','right')],
            *b['codes'][m],*[a[key][m,j] for key in ('ref','err','ed','n0','n1')]])

def result(a,j,k,b):
    w=a['write'][:,j,k]
    d=a['d']
    x=np.where(w,a['point'][:,j],0.)
    L=np.where(b['right']&w,abs(d-x),d+x)
    if k==0:need(np.array_equal(L,a['ed'][:,j]),'L1 mismatch')
    ref=a['ref'][:,j]
    h4=np.where(w,a['err'][:,j],ref)
    n0=a['n0'][:,j]
    n1=np.where(w,a['n1'][:,j],n0)
    return dict(w=w,L=L,ref=ref,h4=h4,n0=n0,n1=n1,c=w&b['right'],wrong=w&b['D']&~b['right'])

# Counts are always raw. Rates and risks on the graph30 row are means of graph statistics.
COUNTS='nH nD H_alarm H_write H_defer H_noalarm D_pre D_A1P1 D_A1P0 D_A0P1 D_A0P0 D_alarm D_noalarm D_R3 D_R1 D_list_slots D_wrong_slots D_write D_right D_wrong D_nowrite D_defer D_defer_first_correct D_worse D_worse_tol D_gain_tol D_near_nonzero D_equal D_vs4_worse D_vs4_better'.split()
def stats(h,t,b,y,d):
    A=b['alarm'];P0=b['pre'];W0=y['w'];F=b['right']
    r=y['ref'][t]; u=y['h4'][t]
    x=A[t]; z=P0[t]
    R=dict(nH=len(h),nD=len(t),H_alarm=A[h].sum(),H_write=W0[h].sum(),H_defer=(A[h]&~W0[h]).sum(),
       H_noalarm=(~A[h]).sum(),D_pre=z.sum(),D_A1P1=(x&z).sum(),D_A1P0=(x&~z).sum(),
       D_A0P1=(~x&z).sum(),D_A0P0=(~x&~z).sum(),D_alarm=x.sum(),D_noalarm=(~x).sum(),
       D_R3=b['hit'][t].sum(),D_R1=F[t].sum(),D_list_slots=b['size'][t].sum(),
       D_wrong_slots=b['size'][t].sum()-b['hit'][t].sum(),D_write=W0[t].sum(),
       D_right=y['c'][t].sum(),D_wrong=y['wrong'][t].sum(),D_nowrite=(~W0[t]).sum(),
       D_defer=(x&~W0[t]).sum(),D_defer_first_correct=(F[t]&~W0[t]).sum(),
       D_worse=(u>r).sum(),D_worse_tol=(u>r+TOL).sum(),D_gain_tol=(r>u+TOL).sum(),
       D_near_nonzero=((r!=u)&(r<=u+TOL)&(u<=r+TOL)).sum(),D_equal=(r==u).sum(),
       D_vs4_worse=(u>d[t]).sum(),D_vs4_better=(u<d[t]).sum())
    need(list(R)==COUNTS and R['D_A1P1']==R['D_R3'] and R['D_pre']==R['D_R3']+R['D_A0P1']
         and R['D_right']+R['D_wrong']+R['D_nowrite']==len(t)
         and R['D_defer']+R['D_write']==R['D_alarm'] and R['H_defer']+R['H_write']==R['H_alarm']
         and R['D_defer_first_correct']==R['D_R1']-R['D_right']
         and sum(R['D_'+k] for k in ('worse_tol','gain_tol','near_nonzero','equal'))==len(t),'balance')
    R={k:int(v) for k,v in R.items()}
    for k in ('H_alarm','H_write','H_defer','D_alarm','D_R3','D_R1','D_write','D_right','D_wrong',
              'D_nowrite','D_defer','D_worse','D_worse_tol','D_vs4_worse','D_vs4_better'):
        R[k+'_rate']=R[k]/R['n'+k[0]]
    R.update(R3_given_alarm=frac(R['D_R3'],R['D_alarm']),right_given_write=frac(R['D_right'],R['D_write']),
        retain_correct=frac(R['D_right'],R['D_R1']),D_write_given_alarm=frac(R['D_write'],R['D_alarm']),
        H_write_given_alarm=frac(R['H_write'],R['H_alarm']),MAE_correct=mean(y['L'][t][y['c'][t]]),
        L1_H=mean(y['L'][h]),L1_D=mean(y['L'][t]),H4_ref=mean(r),H4_H=mean(y['h4'][h]),H4_D=mean(u),
        flex_H=np.sqrt(mean(y['n1'][h])),flex_D=np.sqrt(y['n1'][t].sum()/y['n0'][t].sum()),
        H_H4_p95=perc(y['h4'][h]),D_H4_p95=perc(u))
    return R

def aggregate(rows):
    r={}
    for k in rows[0]:
        v=[a[k] for a in rows]
        if k in COUNTS:r[k]=sum(v)
        else:
            need(all(z is None for z in v) or all(z is not None for z in v),'partial graph denominator '+k)
            r[k]=mean(v) if v[0] is not None else None
    return r

def compare(r,base):
    z=r.copy()
    delta=r['H4_ref']-r['H4_D']
    h=r['H4_H']
    z.update(saved_H=base['H_write']-r['H_write'],lost_correct=base['D_right']-r['D_right'],
             avoided_wrong=base['D_wrong']-r['D_wrong'],delta_H_write=r['H_write_rate']-base['H_write_rate'],
             delta_D_right=r['D_right_rate']-base['D_right_rate'],delta_D_wrong=r['D_wrong_rate']-base['D_wrong_rate'],
             delta_H4_D=r['H4_D']-base['H4_D'],delta_H4_H=h-base['H4_H'],
             p_star=h/(delta+h) if delta>0 else None,
             crossing=('interior' if h>0 else 'at_zero') if delta>0 else
                ('equal_all' if h==delta==0 else 'no_gain'))
    for p in MIX:
        v=mix(r,p)
        tag=f'R_{p:g}pct'
        z[tag]=v
        z[tag+'_minus4']=v-mix(base,p)
        z[tag+'_minus_never']=v-p/100*r['H4_ref']
    return z

def tails(a,j,k,b,y):
    D=b['D'];H0=~D; A=b['alarm']; w=y['w']; c=y['c']; u=y['h4']; r=y['ref']
    for label,flag in [('H',H0),('H_write',H0&w),('H_nowrite',H0&~w),('H_defer',H0&A&~w),
                       ('H_noalarm',H0&~A),('D',D),('D_right',c),('D_wrong',y['wrong']),
                       ('D_nowrite',D&~w),('D_noalarm',D&~A),('D_defer',D&A&~w),
                       ('D_defer_correct',b['right']&~w),('D_defer_wrong',D&A&~w&~b['right'])]:
        m=np.flatnonzero(flag)
        n=len(m); un=u[m]; rn=r[m]; dl=un-rn; l=y['L'][m]; f=y['n1'][m]; s=y['n0'][m].sum()
        ch=un-a['err'][m,j]
        def pos(x):
            return int(m[np.argmax(x)]+N) if n else None
        yield dict(design=LAYOUTS[j],q_pct=QS[k],group=label,n=n,parent_n=N,share=n/N,
           L1=mean(l),L1_p95=perc(l),L1_max=max(l) if n else None,H4_ref=mean(rn),H4=mean(un),
           H4_p95=perc(un),H4_max=max(un) if n else None,max_row0=pos(un),delta_p95=perc(dl),
           delta_max=max(dl) if n else None,delta_max_row0=pos(dl),
           worse=int((dl>0).sum()),worse_rate=frac(int((dl>0).sum()),n),worse_tol=int((un>rn+TOL).sum()),
           equal=int((rn==un).sum()),near_nonzero=int(((un!=rn)&(un<=rn+TOL)&(rn<=un+TOL)).sum()),
           vs4_up=int((ch>0).sum()),vs4_down=int((ch<0).sum()),vs4_same=int((ch==0).sum()),
           vs4_delta_mean=mean(ch),vs4_delta_sum=float(ch.sum()),vs4_max_row0=pos(ch),
           flex_ref_sq=s,flex_err_sq=f.sum(),flex_D=np.sqrt(f.sum()/s) if s>0 else None,
           flex_H=np.sqrt(f.mean()) if n and label[0]=='H' else None)
