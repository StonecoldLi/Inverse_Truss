"""Semi-synthetic amplitude challenge on measured bottom-surface returns.
Shifts are virtual and do not regenerate occlusions, sight lines or a deformed FE global geometry.
"""
from geometry import *
def sample(X,j,rec):
    lo,hi=edges[j-1];a,b=xy[lo],xy[hi];L=np.linalg.norm(b-a)
    u=(b-a)/L;w=np.array([u[1],-u[0]])
    p=X[:,:2]-a
    s=(p@u)/L;v=p@w
    lateral=(1-s)*float(rec['t0'])+s*float(rec['t1'])
    x=abs(v-lateral)<.082
    m=(s>=.10)&(s<.90)&x
    s,v,z=s[m],(v-lateral)[m],X[m,2]
    h=height(np.array([a,b]));reference=(1-s)*h[0]+s*h[1]
    return s,v,z-reference
def detect(points,shift,two=False):
    s,v,h=points
    w=np.sin(np.pi*s);z=h+w*shift
    M=np.c_[np.ones(len(s)),s,v,w]
    if two:M=np.c_[M,np.sin(2*np.pi*s)]
    ix=np.floor(s*20).astype(int)-2
    use=np.zeros(len(s),bool)
    for k in range(16):
        ids=(ix==k)&(abs(z)<.20)
        if ids.sum()<35:continue
        y,e=np.histogram(z[ids],bins=np.arange(-.20,.2021,.002))
        peak=e[gaussian_filter1d(y.astype(float),1.7).argmax()]+.001
        use|=ids&(abs(z-peak)<.012)
    count=np.bincount(ix[use],minlength=16)
    if np.sum(count>=35)<12:return dict(ok=0,n=use.sum(),bins=np.sum(count>=35),amp=np.nan,error=np.nan,second=np.nan)
    # Give each valid slice equal leverage. A transversely tilted line is allowed in every case.
    for threshold in [.012,.009,None]:
        count=np.bincount(ix[use],minlength=16);good=count>=35
        use=use&good[ix];scale=1/np.sqrt(count[ix[use]])
        b=np.linalg.lstsq(M[use]*scale[:,None],z[use]*scale,rcond=None)[0]
        if threshold is not None:use=abs(z-M@b)<threshold
    return dict(ok=int(good.sum()>=12),n=use.sum(),bins=good.sum(),amp=b[3],error=np.median(abs((M@b-z)[use])),second=b[4] if two else 0.)
def samples(tag):
    X=np.load(W/f'patch{tag}.npy').astype(float)-centres[tag]
    X=X[abs(X[:,2]-height(X[:,:2]))<1.1]
    tree=cKDTree(X[:,:2]);raw=read(R/f'edges{tag}.csv')
    graph=json.loads((R/'third_graph.json').read_text(encoding='utf8'))
    for j in graph['design_edges'] if tag!='24' else graph['common_edges']:
        lo,hi=edges[j-1];a,b=xy[lo],xy[hi]
        q=sample(X[tree.query_ball_point((a+b)/2,.42*np.linalg.norm(b-a))],j,raw[j-1])
        yield j,q
def run():
    values={};z=[];yy=[];ref=np.array([float(v['L22'])for v in read(R/'chords.csv')])
    for tag in ['22','23','24']:
        for j,pts in samples(tag):
            t=detect(pts,0.);values[tag,j]=t
            z.append(dict(epoch=tag,edge=j,**t))
            if tag=='24':
                for den in [3000,1000,500,200,100]:
                    for sign in [-1,1]:
                        inj=sign*ref[j-1]/den
                        b=detect(pts,inj)
                        yy.append(dict(edge=j,den=den,sign=sign,added=inj,**b,delta_fixed=b['amp']-t['amp'],delta_cross=b['amp']-values['22',j]['amp'],relative_error=abs((b['amp']-t['amp'])/inj-1)))
        print('read',tag,flush=True)
    save('scan_shape.csv',z)
    assert all(x['ok'] for x in z if x['epoch']!='24')
    dist={tag:np.array([values[tag,j]['amp']-values['22',j]['amp'] for t,j in values if tag==t])for tag in ['23','24']}
    cutoff=max(abs(dist['23']))
    for v in yy:
        v.update(pass_signed=int(v['ok'] and v['delta_cross']*v['sign']>cutoff),pass_abs=int(v['ok'] and abs(v['delta_cross'])>cutoff))
    save('injection_trials.csv',yy)
    out=[]
    for den in [3000,1000,500,200,100]:
        q=[v for v in yy if v['den']==den]
        a=np.array([v['relative_error'] for v in q if v['ok']])
        out.append(dict(den=den,n=len(q),valid=sum(v['ok'] for v in q),pass_signed=sum(v['pass_signed']for v in q),pass_abs=sum(v['pass_abs'] for v in q),med_rel=np.median(a) if len(a)else np.nan,p90_rel=np.quantile(a,.9) if len(a)else np.nan,max_rel=max(a)if len(a)else np.nan))
    save('injection_summary.csv',out)
    info=dict(threshold=cutoff,n23=len(dist['23']),n24=len(dist['24']),median23=np.median(abs(dist['23'])),median24=np.median(abs(dist['24'])),max24=np.max(abs(dist['24'])),exceed24=int((abs(dist['24'])>cutoff).sum()),n_total=len(yy))
    report('injection.json',info);print(info)
    for v in out:print(v)
if __name__=='__main__':run()

