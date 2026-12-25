"""Index the exact project inputs. No directory walk, no solver, no remote data."""
from freeze import *

def inventory(build):
    refs={}
    def put(path,role,fields,pin=None):
        name=rel(path)
        need(not path.is_relative_to(W),'local output as source')
        if name not in refs:
            raw=path.read_bytes()
            refs[name]=dict(path=name,roles=[],fields=[],bytes=len(raw),sha256=sha(raw))
        entry=refs[name]
        need(pin is None or pin==entry['sha256'],'source changed '+name)
        if role not in entry['roles']:entry['roles'].append(role)
        if fields not in entry['fields']:entry['fields'].append(fields)
    logs=[]
    for log in ['freeze','history','h4','bootstrap']:
        for i,r in enumerate(table((W/(log+'_access.csv')).read_bytes()),2):
            path=ROOT/r['path']
            need(sha(path.read_bytes())==r['sha256'] and r['decision']=='allow','access pin')
            logs.append(dict(stage=log,line=i,**r))
            if not path.is_relative_to(W):
                put(path,log+'/'+r['role'],r['fields'],r['sha256'])
    todo=B/'astra_phase3_stage3_todo_v1.0_20261225.md'
    put(todo,'protocol','55-92,199-246,latest K3-01/02',
        'f43ae9750c87ad04768efa2dd325d7745958dbda930e8b64eb86a41b36b3b65a')
    for task in ['S3-01','S3-02']:
        for n in ['review/review.md','key/decision.md','work/v1_1/README.md','work/v1_2/README.md']:
            put(B/task/n,'release check','scope,version,conditions')
    for path,anchors in [
        (B/'S3-01/work/protocol.md','19-37,41,46,57,64-66'),
        (B/'S3-01/work/claims.csv','claims on update'),
        (B/'S3-01/work/outline_delta.md','corrections'),
        (B/'S3-02/work/v1_1/handoff.md','version 1.1'),
        (B/'前期思考/ver_1/网架损伤反演_文献对照与创新建议.md','159-169,187'),
        (V/'README.md','location'),
        (V/'verification_experiments.py','288-342 read only'),
        (V/'大纲与ver1综合审查及创新研究方案.md','145-156'),
        (P/'Phase_3_空间网架杆件损伤反演与模型修正_研究汇报详细大纲_20261225.md','781'),
        (P/'stage_1/T04-B/README.md','intervals and publication'),
        (H.parent/'review/restoration/review.md','5-10'),
        (C/'README.md','simulation design'),(R/'README.md','H4 and flexibility'),
        (C/'predictor.py','9-35 ranking and tie policy'),(C/'grade.py','B_cont aggregation'),
        (R/'recover.py','28-37,55-60,67-103,119-157')]:
        put(path,'method review',anchors)
    put(B/'S3-01/work/evaluation/streams.csv','evaluation only','S3-03 historical streams 31,32')
    for path,pin in json.loads((W/'interface_checks.json').read_bytes())['sha256'].items():
        put(B/'S3-02/work'/path,'synthetic interface','B / artificial constants / package pins',pin)
    for path in (C/'submission.npz',C/'keys.npz',R/'errors.npz',V/'selective_updating_pareto.csv'):
        put(path,'check_cases','B_cont / execution-side cross-check')
    outputs=[]
    for k in sorted(refs):
        e=refs[k]
        for field in ('fields','roles'):
            e[field]=' | '.join(e[field])
        outputs.append(e)
    for name,rows in [('sources.csv',outputs),('access.csv',logs)]:
        save(name,emit(rows),build)
    print('PASS',len(outputs),'sources,',len(logs),'recorded data reads')
if __name__=='__main__':
    need(sys.argv[1:] in ([],['--build']),'arguments')
    inventory(bool(sys.argv[1:]))
