"""Batch dispatcher. Holds only the registered reading arrays, routes anonymous slices."""
import ast
def jsonline(x):
    return (json.dumps(x,separators=(',',':'),default=encode,allow_nan=False)+'\n').encode()
def ids(seq):return '|'.join(map(str,seq))
def numbers(s):return [int(j) for j in s.split('|') if j]
def prep(mode):
    b=b'';kernels={};cuts={}
    if mode=='optical':
        source=get('optical.py').decode()
        tree=ast.parse(source)
        keep={'_o_single','_o_cost','_o_sd','_o_amp'}
        tree.body=[v for v in tree.body if not isinstance(v,ast.FunctionDef) or v.name in keep]
        kernels['optical_kernel']=ast.unparse(tree)
        assert 'rng' not in kernels['optical_kernel'] and 'truth' not in kernels['optical_kernel']
    else:
        b=get('nominal.npz' if mode=='node' else 'boxes.npz')
        kernels['local.py']=get('local.py').decode()
        if mode=='node':
            kernels['nodekern.py']=get('nodekern.py').decode()
            cuts={r['layout']:float(r['cut']) for r in rows('cuts.csv')}
    return jsonline(dict(mode=mode,bytes=len(b),kernels=kernels,cuts=cuts))+b
def call(proc,q):
    proc.stdin.write(jsonline(q));proc.stdin.flush()
    line=proc.stdout.readline()
    assert line,'inference worker closed'
    return json.loads(line)
def screening(proc):
    model=load('nominal.npz');cfg=obj('config.json')
    signals=load('frames.npz')['frames']
    L=cfg['layouts']
    assert signals.shape==(1344,2,2,260)
    items=[];decisions=[];detail=[];requests=[]
    for i,x in enumerate(signals):
        for k in L[i%6:]+L[:i%6]:
            sl=x[:,:,model[k]]
            pre,r,ms,ad=call(proc,dict(layout=k,frames=sl,mask=np.isfinite(sl)))
            top=pre['top'];fine=(pre['fine'] if k!='X72' else 0)
            assert len(set(top))==len(top)<=3 and set(top)<=set(range(1,337))
            assert not fine or fine==top[0]
            items.append(dict(id=i,layout=k,pre=ids(top),initial=int(pre['alarm']),valid=int(pre['valid']),
                fine=fine,edge=ids(pre['edge']),scores=ids(pre['scores']),best=pre['best'],ms=ms))
            detail.append(pre)
            if k!='X72':
                for j in top:requests.append(dict(id=i,layout=k,member=j,G=1,V=int(j==fine)))
            decisions.append(dict(id=i,layout=k,method='node',pre=ids(top),initial=int(pre['alarm']),
                fine=0,reads=int(sl.size),**r,screen_ms=ms,extra_ms=ad,online_ms=ms+ad))
        if i%100==0:budget()
    assert len(items)==8064
    table('shortlist.csv',items);table('requests.csv',requests)
    file('pre.jsonl',b''.join(jsonline(v) for v in detail))
    table('node.csv',decisions)
    dump('screen_commit.json',dict(inputs=dict(inputs),files=dict(outputs),count=len(items),at=now()))
    return len(items)
def answer(proc):
    def readout(k):
        v=load(k);return {(int(i),int(j)):x for (i,j),x in zip(v['keys'],v['values'])}
    G=readout('G.npz');V=readout('V.npz')
    v=rows('shortlist.csv');d=[json.loads(line) for line in get('pre.jsonl').splitlines()]
    assert len(v)==len(d)==8064
    dec=[]
    for q,p in zip(v,d):
        k=q['layout']
        if k=='X72':continue
        i=int(q['id']);j=int(q['fine'])
        assert (j,p['top'],int(p['alarm']))==(p['fine'],numbers(q['pre']),int(q['initial']))
        lines=[G[i,h] for h in p['top']]
        raw=V[i,j] if j else None
        r,ms=call(proc,dict(pre=p,lines=lines,raw=raw))
        used=288+6*len(lines)+(150 if j else 0)
        assert used<=488 and r['alarm']>=int(q['initial']) and set(numbers(r['top']))<=set(p['top'])
        dec.append(dict(id=i,layout=k,method='local',pre=q['pre'],initial=q['initial'],fine=j,
            reads=used,**r,screen_ms=q['ms'],extra_ms=ms,online_ms=float(q['ms'])+ms))
        if i%100==0:budget()
    assert len(dec)==6720
    table('local.csv',dec)
    return len(dec)
def opred(proc):
    line=load('optical_frames.npz')['line'];order=np.array(obj('config.json')['order'])
    cc=rows('optical_cuts.csv')
    out=[]
    for i,x in enumerate(line):
        for q in cc:
            n=int(q['visible_n']);m=q['method'];sub=order[:n]
            samples=x[sub-1] if m=='sine3' else x[sub-1,1,:]
            t=call(proc,dict(visible=sub,method=m,samples=samples,cut=float(q['cut'])))
            out.append(dict(id=i,**t))
        if i%100==0:budget()
    assert len(out)==8064
    table('optical_submission.csv',out)
    return len(out)
def main():
    mode={'opred':'optical','screening':'node','answer':'local'}[phase]
    get('worker.py')
    initial=prep(mode)
    with subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(W/'worker.py')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=str(W)) as p:
        try:
            p.stdin.write(initial);p.stdin.flush()
            start_worker=json.loads(p.stdout.readline())
            assert start_worker['ready']==mode
            count={'opred':opred,'screening':screening,'answer':answer}[phase](p)
            p.stdin.write(b'END\n');p.stdin.flush()
            end_worker=json.loads(p.stdout.readline())
            assert p.wait(timeout=45)==0 and end_worker['packets']==count and end_worker['peak_mib']<4096
            dump(phase+'_worker.json',dict(**start_worker,**end_worker))
        finally:
            if p.poll() is None:p.terminate()
