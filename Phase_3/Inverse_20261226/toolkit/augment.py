"""Reorder a fixed alarm list after a new station. Uses only nominal inputs and two paired CSVs."""
from inverse import *
def augment(model,rows,cal,extra):
    s=Structure(model);first=infer(s,model,rows,cal)
    ids=[i['member1'] for i in first['suspects']]
    check(first['alarm'] and len(ids),'no eligible initial alarm')
    sites=[t for t in first['next_tests'] if t['type']=='new_XYZ_station']
    check(len(sites)==1,'no new station')
    site=sites[0]
    expected={(L,'node',site['node1'],axis,'um',float(site['sd_um'])) for L in site['loads'] for axis in 'XYZ'}
    check(set(mask(extra))==expected and len(extra)==len(expected),'must match the requested station, axes, precision and loads')
    check(all(int(t.get('n_healthy',1))==site.get('n_healthy',1) and int(t.get('n_current',1))==site.get('n_current',1) for t in extra),'requested frame counts')
    b,y=s.channels(rows);la=b.score(y,return_moments=False)
    check(la['leader'] is not None,'first-stage tied leader: inspect only')
    a,z=s.channels(rows+extra);v=a.score(z,return_moments=False)
    order=sorted(ids,key=lambda i:-v['logw'][i-1]);w=np.array([v['logw'][k-1] for k in order])
    unique=len(w)==1 or w[0]-w[1]>1e-12
    p=np.exp(w-logsumexp(w));suggest=[]
    for j,g in enumerate(order):
        i=g-1;h=a.s[i];r=a.rho[i]
        d=None;ci=None
        if h>0:
            mu=a.T[i]@z/h**2;l=a.lo[i];u=a.hi[i]
            c=float(np.clip(mu,l,u));d=float(c/(1+r*c))
            q=truncnorm.ppf([.025,.975],(l-mu)*h,(u-mu)*h,loc=mu,scale=1/h)
            ci=q/(1+r*q)
        suggest.append(dict(member1=g,estimate=d,conditional95=ci,mass_within_frozen_list=p[j]))
    ok=unique and first['decision']=='update' and suggest[0]['estimate'] is not None
    return dict(alarm=first['alarm'],score_first=first['score'],first_list=ids,requested=site,readings=reading_count(rows+extra),
                suspects=suggest,unique=bool(unique),decision='update' if ok else 'inspect',write_member1=order[0] if ok else None,
                d_write=suggest[0]['estimate'] if ok else 0.,note='Frozen alarm and first list. Conditional estimates cannot recover a missed member.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path)
    r=p.parse_args();d=r.folder
    a=augment(read(d/'model.json'),csv_in(d/'readings.csv'),read(d/'calibration.json'),csv_in(d/'additional.csv'))
    if r.out:save(r.out,a)
    else:print(json.dumps(a,ensure_ascii=False,indent=2,default=lambda q:q.tolist()))

