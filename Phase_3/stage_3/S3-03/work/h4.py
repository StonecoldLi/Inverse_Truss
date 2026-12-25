"""Reconstruct only the already released S2 development H4. Evaluation only."""
from archive import *

def restore(a):
    meta=a['meta']
    p=P/'stage_2/S2-04/work/H4.csv'
    old={int(r['g']):r['H4_free_f8le_sha256'] for r in table(
        read(p,'g,H4_free_f8le_sha256',pin=meta['inputs'][key(p)]))}
    structs={int(r['g']):r for r in table(read(R/'operators.csv','g,H4sha,nmembers,nfree,nZ,test',
                              pin=meta['outputs']['operators.csv']))}
    norm=np.linalg.norm
    extra={}
    rows=[]
    def get(p,names):
        h=meta['inputs'][key(p)]
        need(h==a['sim']['inputs'][key(p)],'operator pin')
        with np.load(io.BytesIO(read(p,','.join(names),pin=h)),allow_pickle=False) as x:
            return {k:x[k] for k in names}
    for g in sorted(a['graph']):
        reg=P/f'stage_1/T03-A/registry/{g}.npz'
        op=P/'stage_2/S2-03/work/artifacts'/('pilot' if g in (35,44,53) else 'design')/f'g{g}/operator.npz'
        x=get(reg,['free','force','rho','E_Pa','area_m2','length_m'])
        G=get(op,['G'])['G']*.001
        z=x['free']%3==2
        f=x['force'].reshape(2,-1).T[x['free']]
        sizes=norm(f,axis=0)
        r=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026122703,g]))).standard_normal(np.sum(z))
        v=r-f[z]@np.linalg.lstsq(f[z],r,rcond=None)[0]
        h=np.zeros(len(z))
        h[z]=v*(np.sqrt(sizes[0]*sizes[1])/norm(v))
        hs=sha(h.astype('<f8').tobytes())
        need(hs==old[g]==structs[g]['H4sha'],f'old H4 digest G{g}, use matching MKL and numpy')
        need(np.max(np.abs((f.T@h)/(sizes*norm(h))))<1.e-10,'orthogonality')
        k=x['E_Pa']*x['area_m2']/x['length_m']
        rho=x['rho']
        h4z=G[:,z]*(G@h)[:,None]*1.e6
        ix=np.flatnonzero(a['g']==g)
        need(G.shape==(len(k),len(z)) and len(k)==int(a['graph'][g]['members']) and
             len(ix)==int(structs[g]['test']) and z.sum()==int(structs[g]['nZ']),'operator shape')
        for j,l in enumerate(LAYOUTS):
            dr=de=0.
            n=0
            for off in range(0,len(ix),320):
                m=ix[off:off+320]
                i0=np.maximum(0,a['t'][m])
                i1=np.maximum(0,a['ids'][m,j,0])
                d=a['d'][m]
                e=a['point'][m,j]
                b=k[i0]*d/(1.-rho[i0]*d)
                c=k[i1]*e/(1.-rho[i1]*e)
                target=b[:,None]*h4z[i0]
                ref=norm(target,axis=1)/np.sqrt(z.sum())
                upd=norm(c[:,None]*h4z[i1]-target,axis=1)/np.sqrt(z.sum())
                written=a['write'][m,j,0]
                dr=max(dr,float(np.max(abs(ref-a['ref'][m,j]))))
                de=max(de,float(np.max(abs(np.where(written,upd,ref)-a['err'][m,j]))))
                need(dr<=1e-9 and de<=1e-9 and np.isfinite(upd).all(),'H4 tolerance')
                for i in np.flatnonzero(~written&a['eligible'][m,j]):
                    extra[(l,int(m[i])+N)]=float(upd[i])
                    n+=1
            rows.append(dict(design=l,g=g,H4sha=hs,n=len(ix),nZ=z.sum(),max_ref_diff_um=dr,
                     max_archive_diff_um=de,eligible_not_written=n))
    need(len(extra)==int((a['eligible']&~a['alarm']).sum()),'extra coverage')
    return rows,extra

if __name__=='__main__':
    make,before,t0=start_run(['h4.py','recal_plan.md'])
    rows,extra=restore(archive())
    finish(make,'h4',{'h4_check.csv':emit(rows)},before,t0)
