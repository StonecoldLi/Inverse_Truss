"""Veto an otherwise permissible write if the load-aligned residuals are too large.
Only for two identification loads. Never changes the alarm or suspect list.
"""
from inverse import *
def check_load(s,rows,member1):
    a,y=s.channels(rows)
    names=list(dict.fromkeys(v['load'] for v in rows))
    check(len(names)==2 and 1<=member1<=len(s.c),'two loads and one valid member required')
    work=[]
    for name in names:
        h=np.array([v['load']==name for v in rows])
        u=s.lu.solve(s.F[name])
        b=[]
        for r in rows:
            if r['load']!=name:continue
            i=int(r['id1'])-1
            v=u[np.searchsorted(s.free,3*i+'XYZ'.index(r['axis']))] if r['kind']=='node' else (s.B[i]@u)[0]/s.L[i]
            b.append(v*1.e6/(np.sqrt(2.)*float(r['sd_frame'])))
        b=np.asarray(b)
        t=a.T[member1-1,h]
        v=b.copy()
        if np.linalg.norm(t)>0:
            n=t/np.linalg.norm(t)
            v=b-n*(n@b)
        available=np.linalg.norm(v)>np.linalg.norm(b)*1.e-9
        work.append(dict(load=name,available=bool(available),
                         nominal_norm=float(np.linalg.norm(b)),remaining_norm=float(np.linalg.norm(v)),
                         z=float(v@y[h]/np.linalg.norm(v)) if available else None))
    k=sum(v['available'] for v in work)
    q=sum(v['z']**2 for v in work if v['available'])
    limit=-2.*math.log(.001)
    return dict(member1=int(member1),loads=work,Q=q,limit=limit,dimension=k,
         compatible=bool(k==2 and q<=limit),
         meaning='Selected-member diagnostic, not a p-value. Verify loads and reference frames if incomplete or incompatible.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--member',type=int,required=True)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    v=check_load(Structure(read(a.folder/'model.json')),csv_in(a.folder/'readings.csv'),a.member)
    if a.out:save(a.out,v)
    else:print(json.dumps(v,indent=2))
if __name__=='__main__':main()

