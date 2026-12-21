from common07 import *
def gate():
    D=R/'dev'
    assert len(read(D/'historical.csv'))==405 and len(read(D/'grid_exposure_plan.csv'))==303
    assert len(read(D/'projection.csv'))==6720 and len(read(D/'local_contacts.csv'))==120
    assert len(read(D/'integral.csv'))==840 and len(read(D/'inputs.csv'))==30
    assert len(read(D/'reference_checks.csv'))==1620 and js(D/'replay.json')['replayed']==56520
    assert js(D/'locked.json')['failures']==0 and js(D/'scored.json')['totals']['scores']==81000
    names=['scored.json','ref_pass.json','locked.json','replay.json','integral.csv','projection.csv','historical.csv','grid_exposure_plan.csv','mock_Y_scores.csv']
    dump(D/'pass.json',dict(passed=True,manifest={p:sha(D/p) for p in names}))
def release():
    assert not (R/'test').exists() and not (R/'release.json').exists()
    assert js(R/'dev/pass.json')['passed']
    fs=['models.csv','exam_plan.md','common07.py','predict07.py','score07.py','draw07.py','inputs07.py','regions07.py','reference07.py','contacts07.py',
        '../00/split_plan.csv','../02/held_design.csv','../02/load_plan.csv','../04/scale_split.csv','../03/model03.py','../03/score03.py','../06/hard_B/hard06.py','../../stage_2/03/ops.py']
    dump(R/'release.json',dict(scope='07.2 only',dev_pass=sha(R/'dev/pass.json'),release=time.time(),frozen={k:sha(R/k) for k in fs}))
if __name__=='__main__':{'07.1':gate,'07.2':release}[sys.argv[1]]()
