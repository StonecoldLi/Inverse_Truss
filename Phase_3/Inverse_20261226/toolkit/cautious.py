"""Optional conditional check before a model write. Does not change the alarm or list.
Assumes one affected member if damaged, uniform d in [0.10,0.25], and
independent Gaussian frame errors with a known intact reference experiment.
"""
from inverse import *
from scipy.special import expit
def parts(logw,rho,member):
    # d-uniform/c-uniform density ratio is between a and 1/a.
    la=np.log((1-.25*rho)/(1-.10*rho))
    own=logw[member]+la[member]
    other=logw-la
    other[member]=-np.inf
    return own,logsumexp(other)
def odds(own,rest,p):
    check(np.isfinite(p) and 0.<p<1.,'require a specified damage probability between 0 and 1')
    return own-np.logaddexp(math.log1p(-p)-math.log(p),rest)
def cautious(model,rows,cal,p,extra=None,check_loads=False):
    check(np.isfinite(p) and 0.<p<1.,'prevalence')
    s=Structure(model)
    if extra is None:
        original=infer(s,model,rows,cal)
    else:
        from augment import augment
        original=augment(model,rows,cal,extra)
        rows=rows+extra
    res=dict(readings=reading_count(rows),additional=extra is not None,damage_prior=p,required_lower=.95,original=original['decision'],
             alarm=original['alarm'],suspects=original['suspects'],
             posterior_lower=None,write_member1=None,d_write=0.,
             decision='inspect' if original['alarm'] else 'retain',
             assumption='Fixed design, correct loads and supports, independent Gaussian errors, one rod, equal role probabilities, uniform severity 10 to 25 percent. Bound concerns the identity only.')
    if original['alarm'] and len(original['suspects']):
        a,y=s.channels(rows)
        pr=a.score(y,return_moments=False)
        i=original['suspects'][0]['member1']-1
        own,rest=parts(pr['logw'],a.rho,i)
        logodds=float(odds(own,rest,p))
        res.update(considered=i+1,posterior_lower=float(expit(logodds)),log_odds_lower=logodds)
        ok=True
        if check_loads:
            from load_check import check_load
            check(extra is None,'the load check is for fixed two-load designs, before adaptive supplements')
            res['load_check']=check_load(s,rows,i+1)
            ok=res['load_check']['compatible']
        if original['decision']=='update' and logodds>=math.log(19.) and ok:
            res.update(decision='update',write_member1=i+1,d_write=original['d_write'])
    return res
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--prior',type=float,required=True,help='assumed probability of damage, e.g. 0.01')
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--check-loads',action='store_true',help='also require two load-aligned residual checks before a model update')
    p.add_argument('--with-station',action='store_true',help='use the additional.csv requested at the first stage, retaining the frozen list')
    v=p.parse_args()
    d=v.folder
    x=read(d/'model.json')
    r=cautious(x,csv_in(d/'readings.csv'),read(d/'calibration.json'),v.prior,csv_in(d/'additional.csv') if v.with_station else None,v.check_loads)
    if r['write_member1'] is not None:
        x['EA_N'][r['write_member1']-1]*=1.-r['d_write']
    v.dest.mkdir(exist_ok=False,parents=True)
    save(v.dest/'prediction.json',r)
    save(v.dest/'proposed_model.json',x)
    print(r['decision'],r['write_member1'],'posterior_lower',r['posterior_lower'])
if __name__=='__main__':main()

