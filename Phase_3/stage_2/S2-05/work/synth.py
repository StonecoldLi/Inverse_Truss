"""Evaluation side. New paired reads, no recovery of old observations or old labels."""
def main():
    fixed=obj('frozen.json')
    assert all(sha(get(k))==h for k,h in fixed['rules'].items())
    code('optical.py')
    g=unpack(hist('graph.npz'));a=unpack(hist('profiles.npz'))
    src=parse(hist('members.csv'));cfg=obj('config.json')
    dgrid=[0.,.1,.25];rgrid=[0.,.001,.002,.005,.01,.02]
    gen=np.random.default_rng(51023);N=g['N']
    kinds=np.array([s['kind'] for s in src]);rev=N[:,0]*N[:,1]<0
    truth=[]
    for kind,reverse in sorted(set(zip(kinds,rev))):
        rods=gen.permutation(np.where((kinds==kind)&(rev==reverse))[0]);shift=gen.integers(20)
        for i,j in enumerate(rods):
            s=(i+shift)%20;di=1+s%2;ri=1+(s//2)%5
            sign=1 if (s//10+(s%10)//2+s%2)%2 else -1
            theta=gen.uniform(0,np.pi)+(sign<0)*np.pi
            for mech,d,r in [('H',0,0),('M',di,0),('B',0,ri),('BM',di,ri)]:
                nr=a['reaction_N'][j,d,r,:,1];active=mech!='H'
                truth.append(dict(group=j+1,member=j+1 if active else 0,mech=mech,di=d,ri=r,d=dgrid[d],
                    r=sign*rgrid[r],theta=theta if r else 0.,kind=kind if active else 'none',
                    reverse=int(nr[0]*nr[1]<0) if active else 0,weak=int(np.min(abs(nr))<1000) if active else 0,
                    C06=nr[0] if active else '',WX=nr[1] if active else '',valid=int(a['valid'][j,d,r,:,1].all())))
    assert len(truth)==1344 and all(t['valid'] for t in truth)
    cases=[dict(id=i,**truth[q]) for i,q in enumerate(gen.permutation(len(truth)))]
    # Set displacements from equilibrium before adding independent instrument errors.
    frames=rng(5).standard_normal((1344,2,2,260))*g['sigma'][None,None,:,None]+1000*g['u'].T
    for i,t in enumerate(cases):
        if t['member']:
            j=t['member']-1
            dx=a['dx_mm'][j,t['di'],t['ri'],:,1]-g['x'][j]
            frames[i,1]+=dx[:,None]*g['T'][:,j]
    # Only the union of acquired physical channels is routed. No label is in either file.
    model=load('nominal.npz')
    mask=np.zeros(260,bool);mask[model['X72']]=True
    frames[:,:,:,~mask]=0.
    line=generate(cases,a,cfg['order'])
    assert np.isfinite(frames).all() and np.isfinite(line).all()
    table('private/truth.csv',cases);pack('frames.npz',frames=frames);pack('optical_frames.npz',line=line)
    dump('source_commit.json',dict(at=now(),files=dict(outputs),cases=1344,shared_channels=int(mask.sum())))
