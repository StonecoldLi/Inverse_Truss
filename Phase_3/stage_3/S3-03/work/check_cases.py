"""S3-03, second execution-side calculation. Read only unless --build. No solver."""
import argparse, csv, hashlib, io, json, math, os
from pathlib import Path
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import threadpoolctl

W=Path(__file__).resolve().parent
H=W.parents[2]/'stage_2/S2-06/work'
N=60000

def need(x, why):
    if not x:
        raise ValueError(why)

def read(path, pin):
    raw=path.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==pin,path)
    return io.BytesIO(raw)

def table(path,pin):
    return list(csv.DictReader(read(path,pin).read().decode('utf-8-sig').splitlines()))

def calculate():
    receipt=json.load(read(W/'freeze_receipt.json','1d348014b3de65d9528067d2e78f5e7780e45847b537ef5f9fd148f47dfe01f0'))
    cuts=table(W/'thresholds.csv',receipt['files']['thresholds.csv'])
    with np.load(read(W/'decisions.npz',receipt['files']['decisions.npz']),allow_pickle=False) as f:
        z={k:f[k] for k in f.files}
    with np.load(read(H/'continuous/submission.npz',receipt['submission']),allow_pickle=False) as src:
        m=src['modes'].tolist().index('B_cont')
        designs=src['designs'].tolist()
        a=src['score'][:,:,m]
        ids=src['ids'][N:,:,m]
        d=src['point'][N:,:,m]
    ranks=np.array([57600,58800,59400,59700,59880,59940,59970])
    limits=np.partition(a[:N],ranks-1,axis=0)[ranks-1].T
    alert=a[N:]>limits[:,0]
    issued=np.where(alert[:,:,None],ids,-1)
    write=(a[N:,:,None]>limits)&(d[:,:,None]>0)&(ids[:,:,:1]>=0)&alert[:,:,None]
    for key,expected in dict(score=a[N:],ids=ids,issued=issued,alarm=alert,point=d,eligible=d>0,
                             tau=limits,row0=np.arange(N,3*N)).items():
        need(np.array_equal(z[key],expected),key)
    need(not z['write'][:,:,-1].any() and np.array_equal(write,z['write'][:,:,:7]),'write')
    with np.load(read(H/'continuous/keys.npz','139a68c5cedf2828c0089e6603f4dad6ebe9e11679b9c8c62a8cfc2f91ad9263'),
                 allow_pickle=False) as f:
        y,t,g=[f[k][N:] for k in ('truth','continuous','gs')]
    with np.load(read(H/'restoration/errors.npz','397a5d7644d8d3ae46ea65b72c2f2a8d3f29944e5bd7f8794c0db37c2dd0a170'),
                 allow_pickle=False) as f:
        ref,err,ed,n0,n1=[f[k][:,:,m] for k in ('ref','err','ed','n0','n1')]
    guide=table(W.parents[1]/'前期思考/ver_2/selective_updating_pareto.csv',
                '54bbe1a2b8993824d43f8bbd814ab2bdcfb0a58556118b7b8219b8661fd9231a')
    need(len(guide)==14 and len(cuts)==16 and (y[:N]<0).all() and (y[N:]>=0).all(),'scope')
    out=[]
    for j,design in enumerate(designs):
        first=ids[:,j,0]
        right=(y==first)&(y>=0)
        # Independently form single-rod vector L1 instead of masking archived ed.
        observed=np.where(right,abs(d[:,j]-t),t+d[:,j])
        h4_0=math.fsum(ref[N:,j])/N
        for k,q in enumerate([4,2,1,.5,.2,.1,.05]):
            cut=cuts[8*j+k]
            need((cut['design'],float(cut['q_pct']),int(cut['rank']),float(cut['update_tau']))==
                 (design,q,ranks[k],limits[j,k]),'threshold')
            w=write[:,j,k]
            loss=np.where(w,observed,t)
            need(np.array_equal(loss,np.where(w,ed[:,j],t)),'L1')
            post=np.where(w,err[:,j],ref[:,j])
            eh,edmg=math.fsum(post[:N])/N,math.fsum(post[N:])/N
            need(h4_0>edmg,'undefined crossover')
            r=guide[7*j+k]
            need(r['design']==design and float(r['alpha_upd_nom_pct'])==q,'pilot keys')
            values=[limits[j,k],100*sum_h(w[:N])/N,100*sum_h(w[N:])/N,sum_h(w[N:]&~right[N:]),
                    sum_h(w&right),math.fsum(loss[N:])/N,math.fsum(loss[:N])/N,edmg,eh,
                    100*eh/(h4_0-edmg+eh),100*((edmg+99*eh)/h4_0-1)]
            for name,v,n in zip(list(r)[2:],values,[6,4,4,0,0,6,6,6,6,4,3]):
                need(round(float(v),n)==float(r[name]),(design,q,name,v,r[name]))
        removed=write[:,j,0]&~write[:,j,3]
        damage=y>=0
        masks={'rare_H_005':~damage&write[:,j,6], 'lost_correct':removed&right,
               'avoided_wrong':removed&damage&~right&(err[:,j]>ref[:,j]),
               'lost_helpful_wrong':removed&damage&~right&(err[:,j]<ref[:,j]),
               'no_alarm':damage&~alert[:,j]}
        for name,mask in masks.items():
            # First matching submission row, not a handpicked extremum.
            rows=np.flatnonzero(mask)
            need(len(rows),name)
            i=int(rows[0])
            x=dict(design=design,case=name,eligible_rows=len(rows),file_row0=i+N,error_row0=i,
                   g=g[i],true0=y[i],true_d=t[i],score=a[i+N,j],alarm=int(alert[i,j]),
                   issued0='|'.join(str(v) for v in issued[i,j] if v>=0),H4_ref_um=ref[i,j])
            for k,tag in [(0,'4'),(3,'05'),(6,'005')]:
                w=write[i,j,k]
                x['out0_'+tag]=first[i] if w else -1
                x['d_hat_'+tag]=d[i,j] if w else 0.
                x['L1_'+tag]=observed[i] if w else t[i]
                x['H4_um_'+tag]=err[i,j] if w else ref[i,j]
                x['flex_sq_'+tag]=n1[i,j] if w else n0[i,j]
            out.append(x)
    return out

def sum_h(mask):
    return int(np.count_nonzero(mask))

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--build',action='store_true')
    make=arg.parse_args().build
    np.eye(2)@np.ones(2)
    threadpoolctl.threadpool_info()
    before=threadpoolctl.threadpool_info()
    need(before and all(x['num_threads']==1 for x in before),'single thread')
    rows=calculate()
    need(before==threadpoolctl.threadpool_info(),'changed pools')
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path=W/'examples.csv'
    raw=buf.getvalue().encode('utf-8-sig')
    if make:
        with path.open('xb') as f:
            f.write(raw)
    need(path.read_bytes()==raw,'examples')
    print('PASS 14 published rows, frozen masks and lists,',len(rows),'first-row examples')
