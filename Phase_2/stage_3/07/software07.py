"""Inventory native project files, verify retained third-party evidence. No commercial solver started."""
from common07 import *
import subprocess
def verify():
    p=root/'Phase_1/probes/p1_a3b_mst_reconcile/_batch_preflight'
    evidence=js(p/'metrics.json')
    assert evidence['numerical_gate'] and evidence['dataset_role']=='synthetic_export_preflight'
    for f,h in evidence['evidence_sha256'].items():assert sha(p/f)==h
    paths=subprocess.check_output(['rg','--files','--hidden','-i','-g','*.grd','-g','*.mst','-g','*.ms1'],cwd=root).decode('utf8').splitlines()
    files=[]
    for f in sorted(paths):
        path=root/f
        role=('parameterized' if 'MST_ref_data_v2' in f and path.name=='model.grd' else 'backup' if 'autosave' in f
              else 'probe' if '_mst_settings_probe' in f else 'fixture' if '_pytest_tmp' in f
              else 'preflight' if '_batch_preflight' in f else 'check')
        files.append(dict(source=f,type=role,sha=sha(path)))
    table(R/'mst_inventory.csv',files)
    assert len(files)==8 and all(a['type']!='check' for a in files)
    rows=[]
    for kind,src in [('MST-Python',evidence['statistics_by_case']),('C7',evidence['C7_APDL_pair_statistics'])]:
        for key,by in src.items():
            for ch,a in by.items():
                assert a['violations']==0
                rows.append(dict(part=kind,key=key,channel=ch,**a))
    table(R/'mst_recheck.csv',rows)
    print(len(files),[(k,{q:sum(v[q]['count'] for v in u.values()) for q in ['u','n','r']}) for k,u in [('MST-Python',evidence['statistics_by_case'])]])
    trials=[]
    for f in ['02','04','05/sample52']:
        runs=read(S/f/'mapdl.csv')
        metrics={k:max(float(a[k]) for a in runs) for k in ['u_rel','N_rel','R_rel','native_rel','applied_rel']}
        assert max(metrics.values())<1.e-6
        trials.append(dict(source=f,n=len(runs),**metrics,ledger_sha=sha(S/f/'mapdl.csv')))
    table(R/'mapdl_recheck.csv',trials)
if __name__=='__main__':verify()
