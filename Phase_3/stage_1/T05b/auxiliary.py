"""Scoped open-file audit for isolated post-processing scripts (standard library only)."""
def start_audit(script,root,allowed_names,allowed_outputs=(),allow_timings=False):
    import os,sys,datetime,json,hashlib,csv,atexit
    from pathlib import Path
    assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
    root=root.resolve();project=root.parents[2]
    assert root==project/'Phase_3/stage_1/T05b'
    logs=root/'logs'
    receipt=logs/datetime.datetime.now().strftime('aux_'+script+'_%Y%m%d_%H%M%S_%f')
    receipt.mkdir()
    allowed={root/name for name in allowed_names}
    allowed.update([root/(script+'.py'),root/'auxiliary.py'])
    output={root/name for name in allowed_outputs}
    seen=[]
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(project):return
        writing=bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_CREAT|os.O_APPEND))
        canonical=p.resolve()==p
        approved=p in output or p.parent==receipt or (not writing and p in allowed)
        if allow_timings and p.parent.parent==logs and p.parent.name.split('_')[0] in 'prepare node bounds issue infer third grade audit'.split():
            approved|=not writing and p.name in ['access.csv','session.json','performance.csv']
        permitted=canonical and approved
        seen.append(dict(path=p.relative_to(project).as_posix(),mode='w' if writing else 'r',allowed=int(permitted)))
        if not permitted:raise PermissionError(p)
    sys.addaudithook(hook)
    def finish():
        code={f:hashlib.sha256((root/f).read_bytes()).hexdigest()for f in [script+'.py','auxiliary.py']}
        with (receipt/'access.csv').open('x',encoding='utf8',newline='')as stream:
            w=csv.DictWriter(stream,fieldnames=['path','mode','allowed']);w.writeheader();w.writerows(seen[:])
        record=dict(script=script,code=code,blocked=sum(1-r['allowed'] for r in seen),access_sha=hashlib.sha256((receipt/'access.csv').read_bytes()).hexdigest())
        (receipt/'record.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    atexit.register(finish)
    return receipt
