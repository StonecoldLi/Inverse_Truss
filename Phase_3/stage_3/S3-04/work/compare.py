"""Evaluation only. Require frozen outputs. No nominal registry access or inference."""
from run import D, U, W, Log, sha, write, save, now
import json,sys
import numpy as np
import pandas as pd

def compare(out):
    sub=json.loads((out/'submission.json').read_text('utf8'))
    assert all(sha(out/f)==h for f,h in sub['files'].items())
    assert all(sha(D/f)==h for f,h in json.loads((out/'preregister.json').read_text('utf8'))['code'].items())
    dest=out/'evaluation'
    dest.mkdir()
    log=Log(dest)
    def read(name):
        assert name+'.csv' in sub['files']
        return pd.read_csv(out/(name+'.csv'),float_precision='round_trip')
    old=pd.read_csv(log.read(W/'cylindrical_load_envelope_audit.csv','n,m,support,original,unweighted,five','evaluation'))
    extracted=json.loads(log.read(W/'verification_summary.json','exp1_cylindrical_summary only','evaluation').read_text('utf-8-sig'))['exp1_cylindrical_summary']
    v1=log.read(U/'网架损伤反演_文献对照与创新建议.md','L36–55','evaluation').read_text('utf-8-sig').splitlines()
    m=read('members')
    n=read('nodes')
    e=read('envelope')
    t=read('totals')
    results=[]
    def check(source,key,stat,ref,value,tol=0):
        good=abs(value-ref)<=tol
        results.append(dict(source=source,key=key,field=stat,expected=ref,actual=value,
                            difference=value-ref,tolerance=tol,ok=good))
        if not good:log.bad(key,stat,1,ValueError('mismatch with '+source))
    for family,i in zip(['C1','C2','F1','ALL'],[40,41,42,43]):
        row=t[(t.family==family)&(t.group=='all')].iloc[0]
        for name,num in zip(['n','low_Z55','low_XYZ35','low','both75'],v1[i-1].split('|')[2:7]):
            check('ver1_L'+str(i),family,name,int(num.replace(',','')),row[name])
    for q,i in zip([50,70,75,80,90],range(49,54)):
        for (family,group),num in zip([('ALL','all'),('C1','all'),('C1','end_web')],v1[i-1].split('|')[2:5]):
            check('ver1_L'+str(i),family+'/'+group,'both'+str(q),int(num.replace(',','')),
                  t[(t.family==family)&(t.group==group)].iloc[0]['both'+str(q)])
    for key,truth in [('end_web',(500,223)),('inner_web',(8564,267))]:
        row=t[(t.family=='C1')&(t.group==key)].iloc[0]
        for name,x in zip(('n','low'),truth):check('ver1_L45',key,name,x,row[name])
    for row in old.itertuples():
        g=int(row.g)
        a=m[m.g==g]
        b=n[n.g==g]
        for key,x in dict(n_nodes=len(b),m_members=len(a),n_fix_nodes=b.support.sum(),
              fix_on_y_edge=(b.support&b.edge_y).sum(),fix_on_x_end=(b.support&b.end_x).sum(),
              ver1_unweighted_blind=a.blind_U.sum(),ver1_in_service_env_q75=(a.blind_U&a.blind_S5).sum(),
              service_env_q75_blind_total=a.blind_S5.sum(),lowD_orig_WX=a.low.sum()).items():
            check('ver2_csv',g,key,getattr(row,key),x)
    for key,x in dict(total_members=len(m),ver1_unweighted_blind_99=m.blind_U.sum(),
               ver1_x_end_webs=(m.blind_U&m.end_x&(m.role=='web')).sum(),
               ver1_in_realistic_5load_env_q75=(m.blind_U&m.blind_S5).sum(),
               realistic_5load_env_q75_blind_total=m.blind_S5.sum()).items():
        check('ver2_summary','C1',key,extracted[key],x)
    # Both row conventions remain visible. Resolve on the pre-existing numerical fingerprint.
    probes=[]
    for g,j,ref in [(25,472,1.220),(33,3106,.02083)]:
        a=m[(m.g==g)&((m.member1==j)|(m.member0==j))]
        probes.append(a)
        b=a.iloc[np.argmin(abs(a.D.values-ref))]
        key=f'G{g}-row0-{b.member0}'
        check('ver1_L55',key,'D',ref,b.D,.0005 if g==25 else .000005)
        check('ver1_L55',key,'U_over_median',2.209 if g==25 else 1.529,b.U_over_median,.0005)
        if g==33:
            for name,v,tol in [('N_C06',-19.46,.005),('N_WX',10.04,.005),('D25',.06062,.000005),('power_cap',.0522,.00005)]:
                check('ver1_L55',key,name,v,b[name],tol)
    save(dest,'index_probe',pd.concat(probes))
    save(dest,'historical',results)
    log.close()
    write(dest/'receipt.json',dict(time=now(),submission_sha256=sha(out/'submission.json'),
          n_checks=len(results),mismatches=len(log.fail),files={p.name:sha(p) for p in dest.glob('*.csv')}))
    print('historical checks',len(results),'mismatches',len(log.fail))
if __name__=='__main__':
    assert len(sys.argv)==1 or len(sys.argv)==2 and sys.argv[1].isidentifier()
    compare(D if len(sys.argv)==1 else D/sys.argv[1])
