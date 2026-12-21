from run import *
from mechanics import *
import io
def main():
    need(len(read('mirror.csv'))==4 and all(r['passed']=='1' for r in read('mirror.csv')),'mirror first')
    need(stamp(TO)=='bae1e28720644430999c020c746f67f0e532e45dc622c7d0ab87643dd926af03' and stamp(K1)=='6d3b4b0daa9589df6771bd123e86eb5e1c78c63233462da54c054571a6b328bc','K1 + 1.4')
    need(read('split.csv')[0]['tag']==TAG,'group')
    src=SRC.read_bytes();pin=sha(src)
    need(pin==obj(H/'nominal/manifest.json')[TAG]['sha']=='bc169eccb0970527ca28501efda3fce62f2ef9a9a53a9e434afc1b78ad71d672','source pin')
    x=dict(np.load(io.BytesIO(src),allow_pickle=False))
    need(str(x['tag'])==TAG and len(x)==25,'fields')
    y={k:x[k].tolist() for k in keys+['units']}
    y.update(loads=loads,force_N=[x[k].tolist() for k in ['H__direct_combo__C06_F','H__basis__W+X_F']])
    n=x['free'];pool=n[n%3==2]//3
    a=x['xyz_m'][pool];chosen=[];rows=[];g=0;nearest=np.full(len(pool),np.inf)
    for r in range(1,73):
        i=int(pool[g]);node=y['node_ids'][i]
        chosen.append(node)
        rows.append(dict(rank=r,node=node,dof=3*i+2,free_row=y['free'].index(3*i+2),
            x_m=a[g,0],y_m=a[g,1],z_m=a[g,2],nested='|'.join(str(l) for l in [72,36,18,8,4,1] if l>=r)))
        nearest=np.minimum(nearest,np.sum((a-a[g])**2,axis=1));nearest[g]=-1
        g=int(np.argmax(nearest))
    need(chosen[:8]=='9 98 93 62 32 80 75 66'.split(),'prefix')
    y['sensors']=chosen
    start=time.perf_counter()
    s=Structure(y)
    prep_ms=1000*(time.perf_counter()-start)
    y['sigma_mm']=s.sigma.tolist()
    registered=physical(y)
    table('layout.csv',rows)
    dump('visible/model.json',y)
    need(physical(obj('visible/model.json'))==registered,'model roundtrip')
    F=s.F[n];f3=x['H__basis__S_half_F'].ravel()[n]
    coeff=np.linalg.lstsq(F,f3,rcond=1e-10)[0];q=f3-F@coeff
    f_ratio=np.linalg.norm(q)/np.linalg.norm(f3)
    u3=s.lu.solve(f3)[s.pick]*1000
    sep=u3-s.base@coeff
    vis_coef=np.linalg.lstsq(s.base,u3,rcond=1e-10)[0]
    vis=u3-s.base@vis_coef
    need(f_ratio>1e-10 and np.linalg.norm(sep)>1e-8 and np.linalg.norm(vis)>1e-8,'S_half')
    projection=dict(residual_force_ratio=f_ratio,coefficients=coeff,response_left_mm=np.linalg.norm(sep),
                    visible_refit_ratio=np.linalg.norm(vis)/np.linalg.norm(u3),visible_refit_mm=np.linalg.norm(vis),
                    visible_coefficients=vis_coef,u3_norm_mm=np.linalg.norm(u3),rank=int(np.linalg.matrix_rank(np.c_[F,f3])))
    dump('verification/projection.json',projection)
    table('verification/healthy_projection.csv',[dict(rank=i+1,node=chosen[i],C06_mm=s.base[i,0],WX_mm=s.base[i,1],
          S_half_mm=u3[i],fixed_force_weights_resid_mm=sep[i],refit_resid_mm=vis[i]) for i in range(72)])
    norm=s.norm;active=norm>1e-7
    vn=np.zeros_like(s.T);vn[active]=s.T[active]/norm[active,None]
    cs=vn@vn.T;np.fill_diagonal(cs,-np.inf)
    cosine=cs.max(1)
    mid=x['xyz_m'][x['connectivity']].mean(axis=1)
    roles=x['member_role'];pick=[]
    for role,size in zip(('upper_chord','lower_chord','web'),(97,71,168)):
        group=list(np.where(roles==role)[0]);need(len(group)==size,'member counts')
        for kind,priority in [('strong',-norm),('weak',norm),('near',-cosine)]:
            i=min(group,key=lambda i:(priority[i],*mid[i]))
            group.remove(i)
            pick.append(dict(member=s.ids[i],role=role,kind=kind,ansys=int(kind=='near'),template_norm=norm[i],
                        max_cosine=cosine[i],partners='|'.join(s.ids[np.abs(cs[i]-cosine[i])<=1e-12])))
    table('selection.csv',pick)
    names=['plan.md','split.csv','selection.csv','layout.csv','mirror.csv','visible/model.json','verification/projection.json','run.py','mechanics.py','register.py','mirror.py']
    reg=dict(version='T02-A 1.0',timestamp=now(),tag=TAG,source_sha=pin,checklist_before=stamp(TO),K1=stamp(K1),approved=registered,
      files={p:stamp(p) for p in names},static_points=72,prefix=[72,36,18,8,4,1],loads=loads,holdout='S_half',
      excluded_from_supplement=['S_half'],sigma_mm=y['sigma_mm'],fixture_prep_ms=prep_ms,
      rates=[.1,.25],continuous='per member Uniform(0.1,0.25)',seed=211221,shuffle=211222,permutation=211223,
      domain=[0.,.8],tau_abs=1e-7,tau_rel=1e-10,den_min=1e-8,balance_max=1e-9,delta_atol_m=1e-11,
      delta_rtol=1e-6,near_distance=1.,estimate_atol=1e-6,damage_states=672,healthy_states=1,interpolated_states=336)
    dump('config.json',reg)
    print(registered,pick,projection,s.sigma,min(norm),min(1-.8*s.rho),max(s.bres))
    return dict(physical=registered,config=stamp('config.json'),points=len(rows),members=len(s.ids))

