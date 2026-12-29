"""Resource verification only. Preserve the first run and compare exact bytes."""
import run,compare
import sys,json
D=run.D
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isidentifier()
    dst=D/sys.argv[1]
    submit=json.loads((D/'submission.json').read_text('utf8'))
    # Force delayed OpenMP discovery before timing. No actual graph inputs.
    run.pools()
    run.pools()
    before=run.pools()
    assert all(item['num_threads']==1 for item in before)
    sys.argv=['run.py','--replay',dst.name]
    run.main()
    sub2=json.loads((dst/'submission.json').read_text('utf8'))
    assert set(sub2['files'])==set(submit['files'])
    compare.compare(dst)
    skip={'graphs.csv','access.csv','preregister.json','failures.csv','resource.json','first3.json','cylinders.json'}
    paths=sorted(set(submit['files'])-skip)+['evaluation/historical.csv','evaluation/index_probe.csv']
    eq={k:run.sha(D/k)==run.sha(dst/k) for k in paths}
    for name,drop in [('graphs',['time','seconds','peak_MiB']),('access',['time'])]:
        a,b=[run.pd.read_csv(root/(name+'.csv')).drop(columns=drop) for root in (D,dst)]
        eq[name+'_fixed_fields']=a.equals(b)
    info=json.loads((dst/'resource.json').read_text('utf8'))
    assert info['unchanged'] and info['before']==before and all(eq.values())
    assert len(run.pd.read_csv(dst/'failures.csv'))==0
    run.write(dst/'agreement.json',dict(time=run.now(),matches=eq,initial=run.sha(D/'submission.json'),
        repeat=run.sha(dst/'submission.json'),warmup_code=run.sha(D/'recheck.py')))
    print('identical outputs; stable pools',len(eq))
