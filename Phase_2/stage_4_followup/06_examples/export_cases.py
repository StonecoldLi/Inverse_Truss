"""Serialise three labelled examples as input-only, independently inspect the round trip."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model_io import *
def emit(file,x,ids,basic,names,C,desc,g,y):
    a=encode(x,ids,basic,names,C,desc,g)
    path=DEMO/(file+'.json')
    save_case(path,a);case=parse(path)
    ref=combine(case.C,LinearFE(case.x).solve(case.x['F']))
    e=[relative(u,v,f) for u,v,f in zip(ref,y,FLOOR)]
    assert max(e)<1e-9
    return dict(name=file,nodes=len(case.x['xyz_m']),bars=len(case.x['area_m2']),basic=len(basic),combinations=len(names),
                joint_free=case.x['free'].size,u=e[0],N=e[1],R=e[2],sha=sha(path))
def export():
    ledger=[]
    for t in ['dev_F1_S3_01','dev_C2_S3_01','dev_C1_S1_01','dev_F1_S5_02']:
        r=next(r for r in devbook() if r['tag']==t)
        x,ids,keys,y=devget(r);F,C=basic(x)
        ledger.append(emit(t,dict(x,F=F),ids,coeffs()[0],keys[:30],C,
            dict(source='Phase 2, development',case=t,usage='known numerical example; no external validation'),
            dict(included=True,basic='D',density_kg_m3=7850.,acceleration_m_s2=9.81,axis='-Z'),[q[:30] for q in y]))
    t='box05_1_primary';z=load(S/'05/sample52/arrays'/(t+'.npz'));x={k:z[k] for k in GEOM};ids={k:z[k] for k in ('node_ids','member_ids')}
    names=z['keys'][:5].tolist()
    ledger.append(emit(t,dict(x,F=x['F'][:5]),ids,names,names,np.eye(5),
        dict(source='Phase 2, 05 sample52',case=t,usage='five original load vectors retained, gravity corrections disabled'),None,[q[:5] for q in vals(z)]))
    sys.path.insert(0,str(SOFT));from mst_check import read_mst
    x,C,hi,_,keys,r=read_mst()
    n=len(x['xyz_m']);ref=exact(x,C@x['F'])
    print('MST basic names',keys[:8],flush=True)
    ledger.append(emit('mst625',x,x,keys[:8],keys[8:],C,dict(source='MST 2025 parameter specimen',case='625',usage='8 native basic fields; 20 combinations reconstructed'),
        dict(included=True,basic=keys[0],density_kg_m3=7850.,acceleration_m_s2=9.8,axis='-Z'),ref))
    table(DEMO/'roundtrip.csv',ledger)
    print('input models',len(ledger),'max relative error',max(max(j[q] for j in ledger) for q in 'uNR'))
if __name__=='__main__':export()
