"""Regression: contact identity, exact untrimmed least squares, and physical joins."""
from setup02 import *
from Phase_2.src.p2_schema.load_space import _gram,_exact_residual
from projection import solve
from math import sqrt
from held_checks import check_denials
from position_contacts import contacts

def review_regressions():
    # Check the actual call tuple and both ports, not just the number of CSV rows.
    denied=read(OUT/'denied.csv')
    check_denials(denied)
    held=[r for r in denied if r['seat_id']]
    first=held[0]
    sibling=next(r for r in held if r['seat_id']==first['seat_id']
                 and r['entry']==first['entry'] and r['load']==first['load']
                 and r['position']!=first['position'])
    for field,value in [('key',sibling['key']),('key',first['load']),('entry','invalid'),
                        ('position',sibling['position']),('file_calls','1')]:
        invalid=[dict(r,**{field:value}) if r is first else r for r in denied]
        try:
            check_denials(invalid)
        except AssertionError:
            continue
        raise AssertionError(('invalid denial accepted',field,value))
    rows,summary=contacts()
    for name,items in [('point_contacts.csv',rows),('point_contact_summary.csv',summary)]:
        saved=read(OUT/name)
        assert len(saved)==len(items)
        for r,item in zip(saved,items):
            assert {k:v for k,v in r.items() if v}=={k:str(v) for k,v in item.items() if v!=''}
    print('held request tuples verified',len(held),'invalid logs rejected',5,'points checked',len(rows))

def verify():
    out=[]
    def exact(name,A,b,units,expected=None):
        vec=np.zeros((len(b),len(units)))
        if units:vec[units,np.arange(len(units))]=-1000
        val,piv,coef=_exact_residual(_gram(np.column_stack((A,vec)),b))
        [(raw,yes)],_,ids=solve(A,b[:,None],units)
        assert abs(raw-sqrt(float(val)))<1e-14 and yes==(val>=Fraction(9,100))
        assert len(piv)==len(ids)+len(units)
        if expected is not None:assert abs(raw-float(expected))<1e-14
        out.append(dict(test=name,rank=len(piv),eta_raw=raw,exact_ratio=str(val),status='pass'))
    rng=np.random.default_rng(3102)
    A=rng.normal(size=(29,7));A[:,6]=A[:,4];A[:,5]=np.ldexp(A[:,5],-63)
    exact('tiny_repeated_with_unit',A,rng.normal(size=29),[0,2,3])
    val=np.array([3.,9.,3.,1.])
    exact('equal_030',np.eye(4)[:,1:],val,[],.3)
    for t,key,n in [(pilot[0],'S600',8),(cross[0],'L_patch_1',20),(cross[1],'W200',8)]:
        x=geometry(t);z=unpack(Path('work')/t/'forces.npz')
        refs=z['reference'][:n].T[x['free']];v=z['F'][list(z['keys']).index(key),x['free']]
        item=index(read(OUT/'work'/t/'projection.csv'),'space','key')
        exact(t+'/'+key,refs,v,[],item['old8' if n==8 else 'mixed20',key]['eta_raw'])
    table('exact_tests.csv',out)

def coverage():
    projections=read(OUT/'projection_checks.csv')
    assert len(index(projections,'tag','space','key'))==8800
    loads=read(OUT/'loads.csv');ld=index(loads,'tag','key')
    assert len(ld)==8120 and not any(r['zero_free']!='0' for r in loads)
    assert len([r for r in loads if r['primary']=='1'])==120
    assert len([r for r in loads if r['group']=='aux'])==120
    assert Counter(r['tag'] for r in loads)==Counter({t:50 if t in train else 54 for t in order})
    seen=defaultdict(set);loc=[];overlap=set()
    for r in projections:
        key=r['key'];t=r['tag'];space=r['space']
        if not r['eta']:
            assert t in dev and (key in C and space in ('contact','planned') or key in primary and space=='planned')
            assert not r['eta_raw'] and r['new']=='0'
            seen[t,space].add(key)
        else:
            assert float(r['eta_raw'])<=float(r['eta'])+1e-12
            assert int(r['dual_ge_030'])==int(min(float(r['eta']),float(r['eta_raw']))>=.3)
        if r['derived']=='1':assert r['new']=='0' and key.startswith('delta_')
        if t in dev and r['group']=='local':
            assert r['eta'] and r['eta_raw']
            loc.append(r)
            if r['duplicate']=='1' and space=='contact':
                assert r['nearest_reference'].startswith('01_P') and r['new']=='0'
                overlap.add((t,key))
    assert len(loc)==480 and len(overlap)==3
    assert overlap=={(r['tag'],r['key']) for r in loads if r['collision01']=='1'}
    for t in dev:
        assert seen[t,'contact']==set(C) and seen[t,'planned']==set(C+primary)
        z=unpack(Path('work')/t/'forces.npz')
        for k in addtrain[8:]:
            a=z['F'][list(z['keys']).index(k)];b=z['reference'][8+addtrain.index(k)]
            assert not np.array_equal(a,b)
    assert len(index(read(OUT/'equilibrium.csv'),'tag','key'))==8120
    assert {r['tag'] for r in read(OUT/'stability.csv')}==set(order)
    for r in read(OUT/'mapdl.csv'):
        assert all(float(r[q+'_rel'])<=1e-6 for q in ('u','N','R'))
        assert int(r['warnings'])==0
    for t in cross:
        folder=OUT/'mapdl'/('m%02d'%(cross.index(t)+1))
        txt=(folder/'input.dat').read_text(encoding='ascii')
        assert 'ACEL' not in txt and txt.count('ANTYPE,STATIC,NEW')==4 and txt.count('FDELE,ALL,ALL')==4
        log=(folder/'solve.out').read_text(encoding='latin1')
        import re
        assert all(re.search('NUMBER OF '+k+' +MESSAGES ENCOUNTERED= +0',log) for k in ('WARNING','ERROR'))
    print('all checks passed, local coverage',len(loc),'prior overlaps',len(overlap))
if __name__=='__main__':
    review_regressions();verify();coverage()


