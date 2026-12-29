"""Small in-memory release test. No paths to the training or development source data."""
import sys
sys.dont_write_bytecode=True
from response import *
def smoke():
    z=parse(DEMO/'dev_F1_S3_01.json')
    c=change(z,1743,.1,'M');g=change(z,1743,.1,'G')
    on=int(np.flatnonzero(z.ids['node_ids']==127)[0])
    target=int(np.flatnonzero(z.x['free']==3*on+2)[0])
    for case,truth in [(z,-187.99836005679),(c,-.61718789787879),(g,-.61635597792647)]:
        y,delta,check,s,ref=run_case(case,'fe',None,z,True)
        assert max(check['cases']['error_E'])<1e-9
        a=(delta if case.state else y)[0][5,target]*1000
        assert abs(a-truth)<1e-7
        assert len(y[1])==30 and check['cases']['error_joint'].sum()==30
        print('FE',case.state.get('mode','initial'),f'C06 node 127 {a:.8f} mm')
    assert abs(g.state['weight_removed_N']-38.55462577553)<1.e-8
    q=parse(DEMO/'box05_1_primary.json');t=run_case(q,'fe',check=True)
    assert t[2]['cases']['error_joint'].sum()==5
    if '--fe-only' not in sys.argv:
        for method in ('gnn','v4','v64','learned'):
            y,delta,check,details,ref=run_case(z,method,weights(method,11),check=True)
            a=check['cases'];score=a['error_E'].mean()
            if method!='v4':
                gold=jread(DEMO/method/'summary.json')
                assert abs(score-gold['mean_E'])<1e-8
                assert a['error_joint'].sum()==gold['joint_hits']
            assert all(np.isfinite(p).all() for p in y)
            print(method,'C01..C30',f'{100*score:.5f}%',int(a['error_joint'].sum()),'/30')
        z=parse(DEMO/'dev_F1_S5_02.json')
        y,delta,check,details,ref=run_case(z,'gnn',weights('gnn',47),check=True)
        j=int(np.flatnonzero(z.ids['member_ids']==854)[0]);t=check['env']['C']['index'][j]
        a=-ref[1][:,j]/1000
        assert z.names[t]=='C24' and z.names[a.argmax()]=='C02' and not check['priority'][j]
        assert abs(a.max()-a[t]-117.26339628)<1e-6
        print('Mismatch 854',f'{a.max()-a[t]:.6f} kN')
    print('PASS')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Do not use -O.')
    smoke()
