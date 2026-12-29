"""Verify a complete portable package without calling a browser or editing its files.
Node (when available) parses the inline JavaScript in syntax-check mode only.
"""
import os,shutil,re,sys,subprocess,tempfile,io,contextlib
from inverse import *
from prepare_case import prepare
from average_frames import average
from selftest import close
D=Path(__file__).resolve().parents[1]
H=D/'handoff'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def viewer(out):
    h=(D/'逐座结果与测站图.html').read_text(encoding='utf8')
    assert h.count('<script>')==h.count('</script>')==1
    js=h.split('<script>')[1].split('</script>')[0]
    assert all(k not in h for k in ['https:','http:','fetch(','XMLHttpRequest','__RESEARCH_DATA__'])
    ids=re.findall(r'\bid="([^"]+)"',h)
    refs=set(re.findall(r"\$\('([^']+)'\)",js))
    assert refs.issubset(set(ids)) and len(ids)==len(set(ids))
    for link in re.findall(r'\bhref="([^"]+)"',h):assert (D/link).is_file()
    ok='unchecked'
    if shutil.which('node'):
        subprocess.run(['node','--check','-'],input=js.encode('utf8'),check=True)
        ok='syntax only'
    d=json.loads(js.split('const data=',1)[1].split(', M=data.m',1)[0])
    assert len(d['m'])==40 and len(d['r'])==125
    assert set(d['r'])==set(x+y for x in d['m'] for y in 'VSC')|set('VSC')|{'policy','policyT'}
    for i,v in d['r'].items():
        assert list(v)==['none','broad','strict']+(['soft'] if i.startswith('policy') else [])
        for k,z in v.items():
            arr=np.array(z)
            assert arr.shape==(2,4,3) and np.isfinite(arr).all() and arr.min()>=-1.e-12
            assert np.allclose(arr[:,0],arr[:,1:].mean(1),rtol=1.e-10,atol=1.e-12)
    out.update(risk_groups=len(d['r']),html_element_ids=len(ids),script=ok,visual_browser_check=False)
    return d['m']
def main():
    o={}
    models=viewer(o)
    idx=csv_in(H/'index.csv')
    assert len(idx)==len(models)
    members=0
    for q in idx:
        g=q['g']
        path=H/q['path']
        p=path/'model.json';f=H/f'validation_only/G{g}/loads.json'
        assert sha(p)==q['model_sha256'] and sha(f)==q['loads_sha256']
        a=read(p);b=read(f);v=models[g]
        assert v['bars']==a['ends1'] and v['nodes']==np.round(a['xyz_m'],6).tolist()
        assert list(a['forces_N'])[:2]==v['loads'] and b['free_dof0']==a['free_dof0']
        assert np.array(b['forces_N']).shape==(len(a['free_dof0']),3)
        bars=csv_in(path/'members.csv')
        assert len(bars)==int(q['members'])
        assert [[int(z['start1']),int(z['end1'])] for z in bars]==a['ends1']
        assert [int(z['member1']) for z in bars]==list(range(1,len(bars)+1))
        members+=len(bars)
    assert members==54790
    base=csv_in(H/'designs.csv');extra=csv_in(H/'individual_designs.csv')
    assert (len(base),len(extra))==(150,120)
    count=0;keys=set()
    with tempfile.TemporaryDirectory() as tmp:
        for q in base+extra:
            g=q['g'];k=q.get('design',q['arm'])
            dest=Path(tmp)/f'G{g}_{k}'
            assert (g,k) not in keys
            keys.add((g,k))
            with contextlib.redirect_stdout(io.StringIO()):prepare(H,g,k,dest)
            m=read(dest/'model.json');cal=read(dest/'calibration.json')
            inputs=set(v.name for v in dest.iterdir())
            if 'raw.csv' in inputs:
                assert inputs=={'raw.csv','calibration.json','model.json'}
                raw=csv_in(dest/'raw.csv');assert all(not r['value'] for r in raw)
                rows=average([dict(r,value=0.) for r in raw])
                count+=1
            else:
                assert inputs=={'readings.csv','calibration.json','model.json'}
                rows=csv_in(dest/'readings.csv');assert all(not r['healthy'] and not r['current'] for r in rows)
            assert reading_count(rows)==int(q['raw'])
            assert fingerprint(m,rows)==q['fingerprint']==cal['fingerprint']
            assert float(q['threshold'])==cal['alarm']<cal['strict']==float(q['strict_threshold' if 'design' in q else 'write_threshold'])
            if 'design' not in q:
                v=models[g][k]
                assert v['folder']==q['folder']
                assert v['xy']==[[int(r['id1']),r['axis']] for r in rows if r['load']==rows[0]['load']]
                assert len(set(t[0] for t in v['xy']))==int(q['stations'])
                assert all(v[z]==float(q[z]) for z in v if z not in ('xy','folder'))
                assert int(q['raw'])==4*int(q['stations'])*int(q['r'])
        root=Path(tmp)
        result=root/'my_result';loads=root/'my_loads'
        def run(*args):
            return subprocess.run([sys.executable,'-B',*map(str,args)],cwd=D/'toolkit',check=True,stdout=subprocess.PIPE).stdout
        run('inspect_case.py','grid','--dest',result)
        run('augment.py','grid','--out',result/'after_extra.json')
        run('cautious.py','grid','--prior','0.01','--with-station','--dest',root/'my_extra')
        after=read(root/'my_extra/prediction.json')
        assert after['posterior_lower']>.9999 and after['write_member1']==385
        run('cautious.py','grid','--prior','0.01','--check-loads','--dest',root/'my_check')
        prior=read(root/'my_check/prediction.json')
        assert prior['write_member1'] is None and .9417<prior['posterior_lower']<.9418
        assert abs(prior['load_check']['Q']-5.71777917)<1.e-6
        run('predict.py',result/'proposed_model.json','../handoff/validation_only/G25/loads.json','--dest',loads)
        folder=D/'toolkit/grid'
        close(json.loads(run('validate_case.py','grid').decode('utf8')),read(folder/'verification.json'))
        close(read(result/'prediction.json'),read(folder/'prediction.json'))
        assert abs(read(result/'after_extra.json')['d_write']-after['d_write'])<1e-10
        run('predict.py',root/'my_extra/proposed_model.json','../handoff/validation_only/G25/loads.json','--dest',root/'extra_loads')
        close(read(result/'after_extra.json'),read(folder/'augmented.json'))
        assert len(csv_in(loads/'forces_N.csv'))==480 and len(csv_in(loads/'displacements_um.csv'))==366
        checkdir=D/'illustrations'
        for demo,expected,flag in [('G25_nominal','retain',False),('G25_high','update',False),('G25_high','inspect',True)]:
            out=root/(demo+expected)
            case=checkdir/demo
            run('cautious.py',case,'--prior','0.01','--dest',out,*(['--check-loads'] if flag else []))
            answer=read(out/'prediction.json')
            assert answer['decision']==expected
            if flag:assert abs(answer['load_check']['Q']-114.296102107)<1.e-5
            if expected=='update':assert answer['write_member1']==182 and np.isclose(answer['d_write'],.10)
            v=average(csv_in(case/'raw.csv'))
            for r,t in zip(v,csv_in(case/'readings.csv')):
                for k in ('current','healthy','sd_frame'):close(r[k],float(t[k]))
        run('replay_ansys.py','submit','--dest',root/'ansys_case')
        run('replay_ansys.py','grade','--dest',root/'ansys_case')
        assert read(root/'ansys_case/summary.json')['matches_float32']==4704
        run('replay_mst.py','--dest',root/'mst_case')
        assert read(root/'mst_case/summary.json')['states']==24
        o.update(issue_prior=True,paired_load_control=True,checked_ANSYS=True,checked_MST=True)
    o.update(models=len(idx),members=members,base=len(base),single_axis=len(extra),templates=len(keys),
             raw_templates=count,example_commands=True,new_inputs_free_of_truth=True,all_signatures_match=True)
    print(json.dumps(o,indent=2))
if __name__=='__main__':main()

