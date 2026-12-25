"""Pair only identical physical load templates. Check rather than refit the precomputed intervals."""
def main():
    summaries=[json.loads(take(L/(s+'_summary.json')).read_bytes())for s in ['native','limit']]
    summaries.append(json.loads((R/'supplement_summary.json').read_bytes()))
    caps=dict(dx_mm=.002,dy_mm=.005,plus_ue=.5,minus_ue=.5,mean_ue=.5,diff_ue=1.,reaction_N=2.)
    ratios={k:max(r['allowances'][k] for r in summaries)/v for k,v in caps.items()}
    assert max(ratios.values())<=1,ratios
    raw=[rows(L/'native_fields.csv'),rows(L/'limit_fields.csv'),rows('supplement_fields.csv')]
    support={(int(v['member']),v['second'],float(v['d']),float(v['r'])):v for v in rows('support.csv')}
    keyed=defaultdict(list)
    for b,part in enumerate(raw,1):
        for v in part:
            m=int(v['member']);r=float(v['ratio']);n=int(v['n'])
            assert v['checks']=='1' and v['substeps']=='32' and m in specs
            ident=(m,r,float(v['d']),float(v['alpha']),float(v['factor']),n,v['load'])
            x=float(v['dx_mm']);rx=float(v['reaction_N'])
            y=abs(float(v['L'])*r*1e3+float(v['dy_mm']))
            p=float(v['initial_plus_mm']);q=float(v['initial_minus_mm'])
            s=float(v['plus_ue']);t=float(v['minus_ue'])
            axial=(s*p+t*q)/(p+q)
            assert abs(axial-2e9*float(v['axial_int_m'])/(p+q))<1e-7
            record=((s+t+2*axial)/4,x,y,rx)
            if keyed[ident]:assert max(abs(a-b) for a,b in zip(record,keyed[ident][0][1]))<1e-6
            keyed[ident].append((str(b)+'/'+v['case'],record))
    out=[];reversal=[]
    for k,refs in sorted(keyed.items()):
        m,r,d,a,f,n,ld=k
        if ld!='C06':continue
        for other in (['WX','C11'] if m==233 else ['WX']):
            partner=k[:-1]+(other,)
            if partner not in keyed:continue
            i,(ma,xa,y,na)=refs[0];j,(mb,xb,_,nb)=keyed[partner][0]
            assert r>=0
            box=support[m,other,d,r]
            dm=mb-ma
            V=dm+float(box['coef'])*(xb-xa)
            F=dm-float(box['ue_per_N'])*(nb-na)
            values=dict(V=V,F=F,Y=y,U=dm)
            slack={o+'_clearance':min(t-float(box[o+'lo']),float(box[o+'hi'])-t) for o,t in values.items()}
            rec=dict(member=m,second=other,d=d,r=r,alpha=a,factor=f,mesh=n,left=i,right=j,duplicates=len(refs)-1,
                     N_C06=na,N_other=nb,reversal=int(na*nb<0),**values,**slack,contained=int(min(slack.values())>=0))
            (out if other=='WX' else reversal).append(rec)
    assert len(out)==58 and len(reversal)==12,(len(out),len(reversal))
    assert all(q['reversal']==int(q['member']!=233) for q in out) and all(q['reversal'] for q in reversal)
    for group in [out,reversal]:
        tally=Counter((r['member'],r['second'],r['d'],r['r'],r['alpha'],r['factor'])for r in group)
        assert set(tally.values())=={2}
    table('matched.csv',out);table('reversal.csv',reversal)
    assert all(q['contained']for q in out+reversal)
    for summ in summaries:
        assert summ['mesh_ok']==summ['n_comparisons'] and summ['n']==summ['ok']
    unique=len(set(k[:5]+k[6:]for k in keyed))
    assert unique==94
    overall=dict(total={k:sum(v[k]for v in summaries)for k in ['n','steps','warnings','ok','mesh_ok','n_comparisons']},
        cases_by_batch=list(map(len,raw)),unique_single_load=unique,main_physical=len(out)//2,main_mesh_pairs=len(out),
        supplemental_reversal=len(reversal)//2,paired_by_member={m:sum(v['member']==m for v in out)//2 for m in env},
        contained_main=sum(r['contained']for r in out),contained_reversal=sum(r['contained']for r in reversal),
        max_fraction_of_guard=ratios,
        min_headroom={k:min(t[k+'_clearance']for t in out+reversal)for k in 'VFYU'})
    dump('native_check.json',overall);print(overall)
