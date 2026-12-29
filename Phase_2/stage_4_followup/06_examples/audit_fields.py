"""Independently audit all checked examples and the offline result viewer. No web engine required."""
import sys,re,subprocess,json,io,html.parser
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model_io import *
from build_view import ORDER
class Markup(html.parser.HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set()
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:assert a['id'] not in self.ids;self.ids.add(a['id'])
        assert not any(k in a for k in ('href','src','action','srcdoc')),tag
def parse_view(src):
    s=src.read_text(encoding='utf-8')
    left,right=s.split('<script type="application/json" id="records">')
    data,tail=right.split('</script>',1);js=tail.split('<script>',1)[1].split('</script>',1)[0]
    doc=Markup();doc.feed(left+'<script id="records"></script>'+tail)
    ids=set(re.findall(r"(?:\$\(|txt\(|tab\(|options\(|canvas\()'([a-zA-Z]+)'",js))
    assert ids<=doc.ids,ids-doc.ids
    assert s.count('@@DATA@@')==0 and "connect-src 'none'" in s
    assert 'eval(' not in js and 'innerHTML' not in js and 'fetch(' not in js
    return json.loads(data),js
def audit(nocli=True):
    v,script=parse_view(DEMO/'正演算例浏览.html')
    assert [r['tag'] for r in v]==ORDER
    if not nocli:subprocess.run(['node','--check'],input=script.encode('utf8'),check=True)
    report=[]
    for r in v:
        tag=r['tag'];path=DEMO/r['source'];d=DEMO/tag
        z=load(d/'fields.npz')
        c=parse(path);m=r['state'];c=change(c,m['member'],m['drop'],m['mode']) if m else c
        x=c.x;pos=x['xyz_m'];edge=x['connectivity'];A,B=edge.T
        assert r['sha']==sha(path) and r['names']==c.names and r['base']==c.basic
        assert np.array_equal(pos,r['pts']) and np.array_equal(edge,r['con']) and np.array_equal(c.C,r['coeff'])
        assert list(map(int,r['ids']))==list(c.ids['node_ids']) and list(map(int,r['bars']))==list(c.ids['member_ids'])
        assert np.array_equal(x['fixed'],r['fixed'])
        assert np.array_equal(z['actual_F_N'],c.C@x['F'])
        n=len(c.names);free=x['free'];fixed=x['fixed']
        for u,k,t in [('u','u_free_m',1e3),('n','N_tension_N',.001),('r','R_fixed_N',.001),
                      ('ur','FE_u_m',1e3),('nr','FE_N_N',.001),('rr','FE_R_N',.001),
                      ('du','delta_u_m',1e3),('dn','delta_N_N',.001),('dr','delta_R_N',.001)]:
            if k not in z:assert u not in r;continue
            q=np.asarray(r[u])
            if u in ('u','ur','du'):
                assert (q[:,fixed]==0).all()
                q=q[:,free]
            assert np.array_equal(q,z[k]*t) and np.isfinite(q).all()
        assert sum(r['priority'])==jread(d/'summary.json')['priority_count']
        cases=read(d/'cases.csv')
        for j,key in enumerate(c.names):
            H=r['summary'][j]
            assert cases[j]['case']==key
            for k in cases[j].keys()-{'case'}:
                assert (str(H[k])==cases[j][k] or (H[k] is None and not cases[j][k]) or float(cases[j][k])==H[k])
        N=z['N_tension_N'];ref=z['FE_N_N'];J=range(len(A))
        for s,sign in [('T',1),('C',-1)]:
            y=sign*N;fe=sign*ref
            model=y.argmax(0);feidx=fe.argmax(0)
            best=fe.max(0);pred=y.max(0);actual=fe[model,J]
            ok=best>0;L=(best-actual)*.001;b=(pred-actual)*.001
            e=np.asarray(r['ev'][s],dtype=float)
            assert np.array_equal(e[:,0],np.where(pred>0,model,-1))
            assert np.array_equal(e[:,1],np.where(ok,feidx,-1))
            assert np.array_equal(e[:,2],model)
            hit=(pred>0)&(actual>=best-np.maximum(1e-6,1e-8*abs(best)))
            assert np.array_equal(e[ok,8],hit[ok])
            for col,vec in [(3,np.maximum(0,pred)*.001),(4,np.maximum(0,best)*.001),(5,L),(6,b),(7,(best-np.maximum(0,actual))*.001)]:
                q=ok if col>4 else np.ones_like(ok)
                assert np.allclose(e[q,col],vec[q],rtol=1e-9,atol=2e-9),(tag,s,col)
            assert np.allclose((b-L)[ok],((pred-best)*.001)[ok],atol=1e-9)
        if tag=='miss854':
            j=r['bars'].index('854');p=r['ev']['C'][j]
            assert r['names'][p[0]]=='C24' and r['names'][p[1]]=='C02' and abs(p[5]-117.26339628)<1e-7
        if tag in ('feM','feG'):
            q=r['du'][r['names'].index('C06')][3*r['ids'].index('127')+2]
            assert abs(q-(-.61718789787879 if tag=='feM' else -.61635597792948))<1e-9
        # Independent force, moment, energy and constitutive checks on directly loaded FE fields.
        U=z['FE_u_m'];F=z['actual_F_N'];R=z['FE_R_N'];disp=np.zeros_like(F);disp[:,free]=U
        net=F.copy();net[:,fixed]+=R;net=net.reshape(n,-1,3);xyz=pos-pos.mean(0);Lref=norm(np.ptp(pos,axis=0))
        force_den=np.maximum(1e-12,norm(F.reshape(n,-1,3),axis=2).sum(1)+np.abs(R).sum(1))
        force=norm(net.sum(1),axis=1)/force_den
        torque=norm(np.cross(xyz,net).sum(1),axis=1)/(force_den*Lref)
        direction=pos[B]-pos[A];length=norm(direction,axis=1);dire=direction/length[:,None]
        k=x['area_m2']*x['E_Pa']/length
        du=disp.reshape(n,-1,3)[:,B,:]-disp.reshape(n,-1,3)[:,A,:]
        recover=np.sum(du*dire,axis=2)*k
        const=norm(recover-ref,axis=1)/np.maximum(1e-6,norm(ref,axis=1))
        work=F[:,free]@U.T;strain=(ref/k)@ref.T
        identity=norm(work-strain)/max(1e-15,norm(work))
        betti=norm(work-work.T)/max(1e-15,norm(work))
        assert max(force.max(),torque.max(),const.max(),identity,betti)<1e-8,(tag,force,torque,const,identity,betti)
        report.append(dict(example=tag,n=n,bar_cases=N.size,node_cases=len(pos)*n,reaction_entries=R.size,directional_envelopes=2*len(A),
            global_force=force.max(),global_moment=torque.max(),constitutive=const.max(),energy_cross=identity,reciprocity=betti))
    return report
if __name__=='__main__':
    y=audit('--check-js' not in sys.argv)
    if '--publish' in sys.argv:table(DEMO/'field_audit.csv',y)
    print('All views checked.',{k:(sum if k in ('n','bar_cases','node_cases','reaction_entries','directional_envelopes') else max)(r[k] for r in y) for k in list(y[0])[1:]})
