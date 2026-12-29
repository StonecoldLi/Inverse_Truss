"""Export every confirmed mask. Test two held inputs/arm with independently assembled CPU tools."""
from bespoke import *
from information import calc,norm
sys.path.insert(0,str(DIR/'toolkit'))
from inverse import fingerprint,reading_count,Structure,infer
from average_frames import average
from pathlib import Path
H=OUT/'handoff'
def run_exports():
    assert (R/'summary.csv').is_file()
    check_selection()
    cuts={(int(q['g']),q['arm']):q for q in readt(R/'cuts.csv')}
    pos={(int(q['g']),q['arm']):q for q in readt(R/'by_graph.csv')}
    idx=[];records=[];extra=[];small=[]
    root=H/'individual';root.mkdir(exist_ok=True)
    for f,g in each():
        M=model(g);choices=list(configs(M,g))
        x=readj(H/f'models/G{g}/model.json')
        s=Structure(x);union=np.unique(np.concatenate([c.rows for h,c,r in choices]))
        t=get(R/f'truth/{g}.npz')
        pick=[int(np.flatnonzero(t.st==j)[0]) for j in [1,2]]
        n=max(pick)+1
        base=rng(618,36,g).standard_normal((n,2,len(union)))
        for h,c,r in choices:
            u=cuts[g,h];hit=pos[g,h];p=root/f'G{g}/{h}';p.mkdir(exist_ok=True,parents=True)
            rr=[dict(load=M.load[l],kind='node',id1=M.free[j]//3+1,axis='XYZ'[M.free[j]%3],unit='um',sd_frame=c.s.sd,healthy='',current='',n_healthy=r,n_current=r) for l in c.ld for j in c.rows]
            tab(p/'readings_template.csv',rr)
            blank=readt(p/'readings_template.csv');assert reading_count(blank)==c.cost==int(hit['raw'])
            hh=fingerprint(x,blank)
            raw=[dict(load=q['load'],kind=q['kind'],id1=q['id1'],axis=q['axis'],unit=q['unit'],sd_frame=1.25,state=st,rep=j+1,value='') for q in rr for st in ['healthy','current'] for j in range(r)]
            if r>1:tab(p/'raw_template.csv',raw)
            assert fingerprint(x,average([dict(q,value=0.) for q in raw]))==hh
            cal=dict(fingerprint=hh,alarm=float(u['threshold']),strict=float(u['write_threshold']),n=40000,scope=f'618 G{g} / {h}, single nominal structure, independent repeats')
            dump(p/'calibration.json',cal)
            b=norm(M,c)
            cols=np.searchsorted(union,c.rows)
            z=get(R/f'scores/{h}_{g}.npz');o=get(R/f'actions/{h}_{g}.npz')
            for i in pick:
                a=base[i][:,cols].ravel()
                U,_=s.response(M.F[:,:2],int(t.t[i])+1 if t.d[i] else None,t.d[i])
                U0,_=s.response(M.F[:,:2])
                # Split the archived standard normal into two independent means,
                # using a new orthogonal Gaussian component only for this interface check.
                b0=rng(618,96,g,i).standard_normal((2,len(union)))[:,cols].ravel()
                m0=(U0[c.rows]*1.e6).T.ravel()+c.s.sd*(b0-a)/math.sqrt(2.)
                m1=(U[c.rows]*1.e6).T.ravel()+c.s.sd*(b0+a)/math.sqrt(2.)
                filled=[dict(q,healthy=a0,current=a1) for q,a0,a1 in zip(blank,m0,m1)]
                out=infer(s,x,filled,cal,supplement=False)
                assert out['alarm']==o.alarm[i]
                assert [v['member1'] for v in out['suspects']]==o.issued[i][o.issued[i]>0].tolist()
                assert (out['write_member1'] or 0)==o.write[i]*o.strict[i]
                ds=abs(out['score']-z.score[i]);dd=abs((out['d_write'] or 0)-o.dwrite[i]*o.strict[i])
                assert ds<.0002 and dd<1.e-5,(g,h,i,ds,dd)
                small.append(dict(family=f,g=g,arm=h,idx=i,damage=int(t.st[i]==2),abs_score=ds,abs_dwrite=dd,decision=out['decision'],list_matches=1))
            data={}
            for eta in (0.,.10,.30):
                code=str(int(eta*100))
                if eta and r==1:obj=baseobj
                else:obj=calc(b/math.sqrt(1+(r-1)*eta),M.rho,M.w)
                if not eta:baseobj=obj
                data['upper_'+code]=obj['upper']
                extra.append(dict(g=g,family=f,arm=h,eta=eta,repeats=r,**obj))
            assert data['upper_0']>=data['upper_10']-1.e-7 and data['upper_10']>=data['upper_30']-1.e-7
            if h=='V':
                a=next(v for v in readt(OUT/'tables/ceilings.csv') if v['g']==str(g) and v['design']=='vertical')
                assert abs(float(a['upper'])-data['upper_0'])<1.e-8
            row={k:hit[k] for k in ['family','g','arm','stations','eligible','station_ratio','X','Y','Z','r','raw','fa','nh','hits3','nd','alpha','alo','ahi','R3','lo','hi','point','joint','mae','l1','ci_cov']}
            row.update(**data,threshold=u['threshold'],write_threshold=u['write_threshold'],folder=p.relative_to(H).as_posix(),fingerprint=hh)
            idx.append(row)
        print(f,g,'checks',len(small),flush=True)
    assert len(idx)==120 and len(small)==240 and len(extra)==360
    tab(OUT/'tables/individual.csv',idx);tab(H/'individual_designs.csv',idx);tab(OUT/'tables/individual_bounds.csv',extra);tab(OUT/'audit/individual_interface.csv',small)
    print('max score, d_write',max(q['abs_score'] for q in small),max(q['abs_dwrite'] for q in small))
if __name__=='__main__':run_exports()
