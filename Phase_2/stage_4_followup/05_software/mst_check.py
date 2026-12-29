"""Reopen the synthetic 625-member MST example, read exact GRD singles, inspect native text
and distinguish them from reconstituted combinations. Never launches the original writer."""
import sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
P1=ROOT.parents[1]/'Phase_1/probes/p1_a3b_mst_reconcile/_batch_preflight'
sys.path.insert(0,str(P1))
import validate_preflight as raw
def read_mst():
    fixture=jread(P1/'fixture.json')
    evidence=jread(P1/'metrics.json')['evidence_sha256']
    assert all(sha(P1/k)==v for k,v in evidence.items())
    source=dict(raw.blocks((P1/'input.log').read_text(encoding='ascii')))
    groups=raw.blocks((P1/'model.log').read_text(encoding='gbk'));native=dict(groups)
    model,nodes,bars,supports=raw.build_model(P1,source,native)
    assert nodes==[v['id'] for v in model['nodes']] and bars==[v['id'] for v in model['members']]
    op=raw.SparseTruss({'model':model,'state':raw.a3a.state_from([])})
    printed,titles=raw.text_results(groups,nodes,bars)
    assert titles=={z['id']:z['title'] for z in fixture['combinations']}
    val,tags=raw.match_grd(nodes,bars,printed)
    assert len(val)==3 and tags==jread(P1/'export_meta.json')['GRD_basic_tag_map']
    basis,forceerr=raw.read_forces(native,fixture,op)
    # Check all 20 operator-entered rows against the two-decimal MST export.
    A=np.array([v['coefficients'] for v in fixture['combinations']])
    native_C=np.zeros_like(A);names=['静','活1','风1','风2','风3','风4','活2']
    lines=(P1/'load_combinations.txt').read_text(encoding='gbk').splitlines()[1:21]
    for j,line in enumerate(lines):
        assert line.startswith('('+str(j+1)+')')
        for value,label in re.findall(r'\[([\d.]+)\]\[([^\]]+)\]',line):native_C[j,names.index(label)]+=float(value)
    assert np.array_equal(A,native_C)
    C=A[:,[0,0,1,6,2,3,4,5]]
    keys=[*raw.BASIC,*titles.keys()]
    assert keys[8:]==[f'C{i}' for i in range(1,21)]
    hi={name:np.concatenate([a,a@C.T],axis=-1) for name,a in val.items()}
    support_info=raw.reaction_check(hi,keys,supports,op)
    geom=jread(P1/'neutral_a3a.json')
    mm=geom['model'];nid=[a['id'] for a in mm['nodes']];mid=[a['id'] for a in mm['members']]
    pos={v:i for i,v in enumerate(nid)}
    assert nodes==nid and bars==mid
    p=np.array([n['xyz_m'] for n in mm['nodes']]);edges=np.array([[pos[v] for v in e['endpoints']] for e in mm['members']])
    fixed=np.array(sorted(3*pos[r['node']]+'XYZ'.index(r['dof'][-1]) for r in mm['restraints']))
    x={'xyz_m':p,'node_ids':np.array(nid),'member_ids':np.array(mid),'connectivity':edges,'member_role':np.array([e['role'] for e in mm['members']]),
       'E_Pa':np.array([e['nominal_modulus'] for e in mm['members']]),'area_m2':np.array([e['nominal_area'] for e in mm['members']]),
       'fixed':fixed,'free':np.setdiff1d(np.arange(p.size),fixed),'length_m':norm(p[edges[:,1]]-p[edges[:,0]],axis=1),'F':basis.T}
    assert np.array_equal(edges,op.ends) and np.array_equal(p,op.xyz)
    nb=geom['physics']['basis'];external=np.zeros((len(nb),p.size))
    for i,item in enumerate(nb):
        for load0 in item['loads']:external[i,3*pos[load0['node']]+'XYZ'.index(load0['dof'][-1])]+=load0['force_n']
    assert relative(A@external,C@basis.T)<1e-12
    return x,C,hi,printed,keys,dict(support_info,tags=tags,F_roundoff_kN=forceerr,neutral_combined_force_rel=relative(A@external,C@basis.T),
      gravity_m_s2=9.8,bare_weight_N=-basis[2::3,0].sum(),native_coeff_C7=A[6],sha=evidence)
def audit():
    x,C,hi,printed,keys,r=read_mst();c=x['fixed'];f=x['free']
    FE=exact(x);Y=combine(np.vstack([np.eye(8),C]),FE);out=[];n=0
    u=np.zeros((28,x['xyz_m'].size));u[:,f]=Y[0]
    for i,key in enumerate(keys):
        for name,tr,unit,high,scale,low in [('u',u[i]*1000,'mm',hi['u'][...,i].ravel(),.02,True),
                ('N',Y[1][i]/1000,'kN',hi['n'][...,i],.05,True),('R',Y[2][i]/1000,'kN',hi['r'][...,i].ravel()[c],.05,False)]:
            tol=np.maximum(scale,.01*np.abs(tr))
            obs=[('single_GRD' if i<8 else 'linear_from_GRD',high)]
            if low:
                v=printed[key][name.lower()][0]
                obs.append(('printed_single' if i<8 else 'printed_combination',raw.flip_vector_axis(v,1).ravel() if name=='u' else v))
            for source,v in obs:
                err=np.abs(v-tr);bad=int((err>tol).sum())
                if source=='printed_combination' and name=='u':n+=bad
                if source in ('single_GRD','linear_from_GRD'):assert not bad
                out.append(dict(key=key,source=source,channel=name,unit=unit,count=len(tr),max_abs=err.max(),
                    rel=relative(v,tr),violations=bad,ratio_max=(err/tol).max()))
    r.update(printed_displacements_over_tolerance=n,printed_displacements=20*len(u[0]),load_keys=keys,
             num_nodes=len(x['xyz_m']),num_bars=len(x['E_Pa']),fixed=len(c),same_source=True)
    assert n==3459
    return out,r
if __name__=='__main__':
    z,r=audit();table(SOFT/'mst_cases.csv',z);dump(SOFT/'mst_summary.json',r)
    print('native envelope pair coverage',r['native_envelope_distinct_support_case_pairs'],'of',r['native_expected_combination_support_case_pairs'])
    for s in ('single_GRD','linear_from_GRD','printed_combination'):
        print(s,[(q,len(t),sum(v['count'] for v in t),sum(v['violations'] for v in t),max([v['max_abs'] for v in t],default=None)) for q in 'uNR' if (t:=[v for v in z if v['channel']==q and v['source']==s])])
