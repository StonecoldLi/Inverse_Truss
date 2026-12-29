"""Empirical rank calibration from separate, complete paired controls.
Each supplied CSV must contain the entire same ordered mask. No deletion or imputation.
"""
from inverse import *
def fit(model,files):
    check(len(files)>=200,'at least 200 independent complete negative controls')
    s=Structure(model);candidates=[];digests=set()
    for i,f in enumerate(files):
        rows=csv_in(f);mask_hash=fingerprint(model,rows)
        if i==0:arch,_=s.channels(rows);expected=mask_hash
        check(expected==mask_hash,'channel order, precision or units changed in '+f.name)
        v=np.array([(float(t['current'])-float(t['healthy']))/(np.sqrt(2.)*float(t['sd_frame'])) for t in rows])
        digest=hashlib.sha256(v.tobytes()).hexdigest()
        check(digest not in digests,'duplicate paired vector in '+f.name)
        digests.add(digest);candidates.append(arch.score(v,return_moments=False)['score'])
    return dict(fingerprint=expected,alarm=calibrate(candidates,.04)['tau'],strict=calibrate(candidates,.005)['tau'],
                n=len(files),scope='separate supplied healthy controls on an identical design',vector_set_sha256=hashlib.sha256(''.join(sorted(digests)).encode()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('controls',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    check(not a.out.exists(),'use a new output filename')
    save(a.out,fit(read(a.model),sorted(a.controls.glob('*.csv'))));print('Saved',a.out)
