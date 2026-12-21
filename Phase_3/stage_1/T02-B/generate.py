"""Truth side. Generate the two observed loads and permitted action bank by direct FE."""
from packet import *
def main():
    need(not (D/'visible/bindings.json').exists(),'already generated')
    v=obj('validation/pass.json');need(v['registry']==obj('pin.json') and v['code']==hashfile('packet.py'),'precheck')
    tags={};anchors={};checks=[]
    for g in G:
        x=trusted(g);s=Truss(x);m=len(s.k);p=psize(x);ids=x['member_ids']
        modes=[(i,d) for d in (.1,.25,.5,.8) for i in range(m)]
        extra=[] if g=='F1' else [(int(np.where(ids=='157')[0][0]),.24137038778663386)]
        modes+=extra+[(-1,0.)]
        vals=[]
        for i,d in modes:
            if i<0:u=s.u
            else:
                u=s.direct(i,d)
                ref=np.linalg.norm(u-s.u,axis=0);gap=np.linalg.norm((u-s.u)-s.inc(i,d),axis=0)
                k=s.k.copy();k[i]*=1-d
                e=np.linalg.norm(s.stiff(k)@(s.u+s.inc(i,d))-s.F,axis=0)/np.linalg.norm(s.F,axis=0)
                need(max(e)<=1e-9 and np.all(gap<=ref*1e-6+1e-11),'direct')
                for a,l in enumerate(loads):
                    checks.append(dict(graph=g,member=ids[i],d=d,load=l,increment_m=ref[a],error_m=gap[a],balance=e[a],passed=1))
            vals.append(u[s.rows]*1000)
        vals=np.array(vals)
        save('private/'+g+'.npz',responses=vals)
        sparse=np.array([(j,r) for j in range(4*m) for r in range(4)]+[(len(modes)-1,r) for r in range(512)])
        r=streams(g,2);r.shuffle(sparse);z=r.normal(size=(4*m+512,2,p,2))
        cal=streams(g,1).normal(size=(512,2,p,2))
        clean=streams(g,5).permutation(len(modes))
        for key in names(g):
            noise,n=spec(key,x)
            if noise=='none':
                ix=clean;rep=np.zeros(len(ix),int);rnd=0.
            elif key.endswith('_cal'):
                ix=np.full(512,len(modes)-1);rep=np.arange(512);rnd=cal
            else:
                ix,rep=sparse.T;rr=np.where(ix<4*m,ix%m*4+rep,4*m+rep)
                rnd=z[rr]
            mix=np.zeros((len(ix),2,n,2))+rnd*scales(x,noise)[:2]
            b=x['base'][:n,:2]+mix[:,0];c=vals[ix,:n,:2]+mix[:,1]
            packet=raw(x,n,noise,b,c);save('visible/'+key+'.npz',**packet);anchors[key]=seal(packet)
            tags[key]=len(ix)
            i=np.array([modes[j][0] for j in ix])
            d=np.array([modes[j][1] for j in ix])
            save('private/'+key+'.npz',ix=ix,rep=rep,i=i,d=d)
        print(g,len(vals),len(sparse))
    table('validation/direct.csv',checks)
    dump('visible/bindings.json',anchors)
    dump('private/generation.json',dict(time=now(),rows=tags,sha={p.name:hashfile(p) for p in (D/'private').glob('*.npz')},bindings=hashfile('visible/bindings.json')))
    return tags
