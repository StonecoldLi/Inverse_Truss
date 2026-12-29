"""Sample specification for known-change experiments, without screening by response."""
from common import *
from reanalysis import Influence, ErrorBound, refactor_change, lower_bound, uplift, batches
BRIDGE=INPUT/'bridge'
BR={r['g']:r for r in read(BRIDGE/'index.csv')}
BARS=group(read(INPUT/'dev'/'members.csv'),'tag')
LEVELS=[.0001,.001,.01,.10,.25]
WEIGHT=(7850.,9.81)
NOISE=1.25e-6*np.sqrt(2.)
LIMIT=np.array([1e-12,1e-6,1e-6])
def context(g):return dict(g=g,tag=BR[g]['tag'],family='TR' if int(g[1:])>=100 else BR[g]['tag'].split('_')[1])
def bridge(g,extra=False):
    r=BR[g]
    x=load(BRIDGE/(g+'.npz'),r['case_sha'])
    if extra and r['tag'].startswith('dev'):
        t=r['tag'];z=get(t)
        ni=next(rec for rec in read(INPUT/'complex'/'index.csv') if rec['tag']==t)
        q=load(INPUT/'complex'/(t+'.npz'),ni['sha'])
        assert z['keys'][42]=='L_patch_1' and q['keys'][2]=='dipole1'
        x['F']=np.vstack([x['F'],z['F'][42],q['F'][2]])
        x['keys']=np.r_[x['keys'],z['keys'][[42]],q['keys'][[2]]]
    return x
def stations(x,g,rate=35,axis='XYZ',rank='R'):
    n=int(BR[g]['p'+str(rate)])
    nodes=x['rank_'+rank][:n]
    assert len(nodes)==n
    pos=np.full(x['xyz_m'].size,-1,dtype=int)
    pos[x['free']]=np.arange(len(x['free']))
    dofs=3*nodes[:,None]+np.array(['XYZ'.index(a) for a in axis])
    ix=pos[dofs].ravel()
    return ix[ix>=0]
def check_template(g,x,old):
    p=old/g/'readings_template.csv';rs=read(p)
    ix=stations(x,g)
    ks={(k,int(v//3+1),'XYZ'[v%3]) for k in x['keys'][:2] for v in x['free'][ix]}
    got={(r['load'],int(r['id1']),r['axis']) for r in rs}
    assert len(rs)==len(got) and got==ks,(g,len(ks),len(got),list(got-ks)[:2])
    assert all(r['kind']=='node' and r['unit']=='um' and float(r['sd_frame'])==1.25 for r in rs)
    return dict(g=g,stations=int(BR[g]['p35']),directions=len(ix),readings=len(ks),match=1,source_sha=sha(p))
def members(x,g):
    t=BR[g]['tag'];rng=np.random.default_rng(31600+int(g[1:]))
    prior={r['role']:int(r['member'])-1 for r in BARS.get((t,),[])}
    selected=[]
    for name in ['upper_chord','lower_chord','web']:
        ids=np.flatnonzero(x['member_role']==name)
        first=[] if name not in prior else [prior[name]]
        assert not first or first[0] in ids
        rest=np.setdiff1d(ids,first)
        selected+=first+rng.choice(rest,4-len(first),replace=False).tolist()
    m=np.array(selected)
    conn=x['connectivity'];cent=x['xyz_m'][conn].mean(1)
    close=np.flatnonzero((x['member_role']!='upper_chord')&np.isin(conn,conn[m[0]]).any(1))[0]
    far=np.argmax(norm(cent-cent[m[0]],axis=1))
    assert not set(conn[m[0]])&set(conn[far])
    return m,[m[0],close],[m[0],far],m[[0,4,8,9]]
def patterns(x,g):
    q,a,b,c=members(x,g)
    for j,i in enumerate(q):
        yield 'single',j+1,np.array([i]),np.ones(1)
    yield 'near',13,np.asarray(a),np.ones(2)
    yield 'far',14,np.asarray(b),np.ones(2)
    yield 'four',15,np.asarray(c),np.array([1.,.8,.6,.4])
def source(x,I,d):
    # Independent construction by endpoint summation, safe for shared endpoints.
    e=x['connectivity'][I]
    full=np.zeros(x['xyz_m'].size)
    w=7850.*x['area_m2'][I]*x['length_m'][I]*9.81*d
    np.add.at(full,3*e.ravel()+2,np.repeat(.5*w,2))
    return full
def loading(x,g):
    # C06 M + WX + L_patch_1 + dipole1 + C06 G. Trusses use Gtop and Lat M only.
    z=x['F'];keys=list(x['keys'])
    if int(g[1:])<100:
        z=np.vstack([z,z[0]]);keys.append('C06_G')
    gamma=np.zeros(len(z))
    if int(g[1:])<100:gamma[-1]=1.
    return z,keys,gamma
def metadata(x,g,shape,slot,I,weight,level):
    rows=x['member_ids'][I];roles=x['member_role'][I]
    return dict(**context(g),pattern=shape,slot=slot,level=level,
           members=' '.join(map(str,rows)),roles=' '.join(map(str,roles)),
           d=' '.join(f'{j:.10g}' for j in weight*level))
def idxset(x,g):
    return np.unique(np.concatenate([a[2] for a in patterns(x,g)]))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--original',type=Path,default=None)
    a=cli.parse_args();assert_fresh(a.out)
    checklog=[];ids=[]
    for g in BR:
        x=bridge(g,True)
        if a.original:checklog.append(check_template(g,x,a.original))
        for h,l,I,w in patterns(x,g):
            ids.append(metadata(x,g,h,l,I,w,1.))
    if checklog:table(a.out/'templates.csv',checklog)
    table(a.out/'patterns.csv',ids)
    print('verified',len(checklog),'patterns',len(ids))
