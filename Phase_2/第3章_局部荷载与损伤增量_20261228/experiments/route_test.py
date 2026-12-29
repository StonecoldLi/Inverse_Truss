"""Check escalation, weak signal handling, user-specified outputs and hard failures."""
from pathlib import Path
import argparse,sys,json
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from checked_joint import run,Q,judge,table
def check(out):
    rows=[]
    for label,base,need,policy,tol,route in [
       ('relative','G106','increment','signal','.01','band'),
       ('absolute','G106','increment','absolute','.01','band'),
       ('all','G106','all','signal','.01','band'),
       ('weak','G106','sensitivity','strict','.01','band'),
       ('redirect','G106','increment','signal','1e-13','band'),
       ('too_strict','G106','increment','signal','1e-20','band'),
       ('direct','G106','all','signal','.01','fe'),
       ('station_inc','G49','increment','signal','.01','band'),
       ('station_all','G49','all','signal','.01','band')]:
        source=P/'inputs/examples'
        model=source/(base+('_2.json' if base=='G106' else '_6.json'))
        q=source/(base+'_request.json')
        z=run(model,q,out/label,Q(tol),need,policy,route)
        rows.append(dict(test=label,model=base,need=need,policy=policy,tol_um=tol,route=route,attempts=z['attempts'],
                         accepted=int(z['accepted']),decision=z['decision'],selected=z['selected']))
        print(label,z['decision'],z['selected'],flush=True)
    for status in ['exceeds','open']:
        t=dict(increment=dict(absolute={'pass':1},relative={status:1}))
        assert not judge(t,'increment','signal')[1] and judge(t,'increment','absolute')[1]
        t=dict(increment=dict(absolute={status:1},relative={'pass':1}))
        assert all(not judge(t,'increment',p)[1] for p in ['signal','absolute','strict'])
    table(out/'tests.csv',rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    check(ap.parse_args().out)

