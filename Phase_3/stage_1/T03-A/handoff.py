"""Package the T03-A record locally. Verification has no write operations."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from collections import Counter
import math,ast
from auditlog import measured
from zipfile import ZipFile
need(Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode,'in T03-A use -I -B')

def ledger():
    prior=obj('revision/prior.json')
    docs={h:'history/T03-A.1.zip!'+k for k,h in prior['files'].items()}
    docs.update({hashfile(p):p.relative_to(D).as_posix() for p in list(D.glob('*.py'))+list((D/'history').glob('*.txt'))})
    logs=[];incidents=[];pins=hashfile('pins.json')
    receipts=list((D/'logs').glob('*.json'))+list((D/'revision/logs').glob('*.json'))+list((D/'checks').glob('control_*.json'))
    for f in receipts:
        t=obj(f);j=t.get('stage','recheck')
        csvfile=f.with_name(f.stem+'_events.csv') if j=='recheck' else f.with_suffix('.csv')
        ev=read(csvfile)
        need(len(ev)==t['events'] and sum(e['allowed']=='0' for e in ev)==t['blocked'],f.name)
        if t['ok']:need(t['blocked']==0,f)
        current=f.relative_to(D).as_posix() not in prior['files']
        for e in ev:
            k=e['path'].split('/T03-A/')[-1]
            if e['write']=='1':
                # mkdir(exist_ok=True) can refer to the task root itself. Recheck logs use task-relative names.
                base=D if j=='recheck' else ROOT
                need(Path(os.path.abspath(base/e['path'])).is_relative_to(D),'external write')
            if t['ok'] and j in ('train','precheck','fitcheck','infer','a1','a0','c10','pairs','physics','recheck'):
                need(k.split('/')[0] not in ('private','controls','fit_delta','targets','clean_delta') or j in ('train','precheck','fitcheck'),k)
                if current:need(k.split('/')[0] not in ('private','visible','fit','history'),k)
                if j in ('precheck','train','fitcheck'):need(not (k.startswith(('visible/','replay/')) or (k.endswith('.npz') and Path(k).stem not in ids(25))),k)
                else:need(not k.startswith('fit/'),k)
        if 'bindings' in t:need(t['bindings']==pins,'inputs')
        if 'delta_bindings' in t:need(t['delta_bindings']==hashfile('delta_pins.json'),'delta pin')
        src='|'.join(docs[v] for v in t.get('sources',dict(recheck=t.get('source'))).values())
        def thread(k):return '|'.join(str(x['num_threads']) for x in t.get(k,[]))
        if t['ok']:need(all(t.get(k) and all(x['num_threads']==1 for x in t[k]) for k in ('before','after')),'threads')
        torch=t.get('torch_threads',[])
        if current and t['ok'] and j in ('recheck','fitcheck','train','precheck','infer'):
            need(torch==[dict(intra=1,interop=1)]*2,'torch thread readings')
        proc=f.relative_to(D).as_posix()
        logs.append(dict(job=j,started=t['started'],finished=t['finished'],process=proc,ok=int(t['ok']),
            wall_s=t['seconds'],peak_bytes=t.get('peak_bytes'),project_events=t['events'],blocked=t['blocked'],
            before=thread('before'),after=thread('after'),sources=src,command=' '.join(t['command']),
            release='1.1' if current else '1.0',torch_intra='|'.join(str(z['intra']) for z in torch),
            torch_interop='|'.join(str(z['interop']) for z in torch)))
        if not t['ok']:
            incidents.append(dict(process=proc,stage=j,message=t['error'].strip().splitlines()[-1],sources=src))
    logs.sort(key=lambda x:x['started'])
    need(len([r for r in logs if r['job']=='train'])==1,'updates')
    for i in incidents:
        start=next(a['started'] for a in logs if i['process']==a['process'])
        i['resolved_by']=next((v['process'] for v in logs if v['ok'] and v['job']==i['stage'] and v['started']>start),'')
    table('checks/incidents.csv',incidents);table('resources.csv',logs)
    print('processes, incidents, events',len(logs),len(incidents),sum(r['project_events'] for r in logs))
    return len(logs)

def prepare():
    ledger()
    # Record the actual external fields accessed by subscript in neural inference.
    source=ast.parse((D/'neural.py').read_text(encoding='utf-8-sig'))
    out=[]
    for f in ast.walk(source):
        if not isinstance(f,ast.FunctionDef) or f.name not in ('forward','physical','packet'):continue
        fields=sorted(set(n.slice.value for n in ast.walk(f) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name)
            and n.value.id in ('w','y') and isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str)))
        if fields:
            if f.name!='packet':need(set(fields)<={'delta','valid','sig'},fields)
            out.append(dict(function=f.name,line=f.lineno,observations='|'.join(fields)))
    table('checks/features.csv',out)
    print(out)
    need(hashfile('checklist_before.txt')==obj('config.json')['references'][TODO.relative_to(ROOT).as_posix()],'todo snapshot')
    need((D/'create.py').read_bytes().startswith((D/'history/create_register.txt').read_bytes()),'history')
    need(all('base|' not in v['observations'] and 'baseline' not in v['observations'] for v in out),'feature boundary')
    # Independent count via the released record only.
    counts()
    import numpy as np
    c=read('private/cases.csv')
    rep=[]
    for g in ids():
        v=load('replay/'+g+'.npz')
        for ns in (['main'] if g in ids(25) else ['main','fixed']):
            q=[r for r in c if r['g']==g and r['noise']==ns and r['kind'] in ('single','healthy') and float(r['d']) in (0.,.1,.25)]
            keys=[sha(v['delta_mm'][int(r['row'])].tobytes()) for r in q]
            rep.append(dict(g=g,noise=ns,n=len(q),distinct_raw_baselines=len({r['baseline_id'] for r in q}),distinct_deltas=len(set(keys)),
                         equal_pairs=len(q)-len(set(keys)),health=sum(r['kind']=='healthy' for r in q)))
    table('checks/replay_probe.csv',rep)
    print('repeat deltas in primary+health by graph and noise',sum(r['equal_pairs'] for r in rep))
    plot()
    return dict(primary_methods=7,features=out)
def counts():
    a=[r for r in read('evaluation/cases.csv') if r['pool']=='dev' and r['noise']=='main' and r['scope'] in ('primary','healthy')]
    rows=read('results.csv')
    for m in ('A0','B','BX','Bplus','C10','Mask','Shuffle'):
        b=[r for r in a if r['method']==m]
        yy=[r for r in b if r['scope']=='primary']
        hh=[r for r in b if r['scope']=='healthy']
        need(len(yy)==len(hh)==360 and len({(r['g'],r['row']) for r in b})==720,m)
        need(set(Counter((r['g'],r['role'],r['d']) for r in yy).values())=={2},'cells')
        def active(r):return float(r['score'])>float(r['cut']) and int(r['tol_ok'])==1
        z=[sum(map(active,hh)),sum(map(active,yy)),sum(active(r) and r['member']==r['first'] and int(r['group_n'])==1 for r in yy),
           sum(active(r) and int(r['group_n'])<=3 and r['member'] in r['top'].split('|') for r in yy)]
        v,=[r for r in rows if r['pool']=='dev' and r['noise']=='main' and r['scope']=='primary' and r['method']==m]
        need(z==[int(v[k]) for k in ('false_alarm','alarm','hit','top_hit')],m)
        print(m,*z)
def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    import numpy as np
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bdc9ce','xtick.color':'#465a65','ytick.color':'#465a65'})
    fig,ax=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.088,right=.97,bottom=.20,top=.78,wspace=.33)
    def txt(x,y,s,sz=10,co='#153649'):fig.text(x,y,s,fontproperties=font,fontsize=sz,color=co)
    txt(.045,.91,'主档的报警与定位分开看',17)
    txt(.045,.846,'开发 30 图   /   主噪声   /   360 个健康与 360 个损伤   /   种子 11，100 步',10)
    methods=['A0','B','BX','Bplus','C10','Mask','Shuffle']
    rows={r['method']:r for r in read('checks/decision.csv') if r['scope']=='primary' and r['pool']=='dev' and r['noise']=='main'}
    a=ax[0];y=np.arange(len(methods))
    for j,(k,name,color) in enumerate([('alarm','损伤报警','#388892'),('raw_top3','报警前前三','#e5a141'),('top3','报警且前三','#1d3f69')]):
        v=[int(rows[m][k]) for m in methods];yy=y+.26*(j-1)
        a.barh(yy,v,.23,color=color,label=name)
        for i,x in enumerate(v):a.text(x+.38,yy[i],str(x),va='center',fontsize=8,color=color)
    a.set_yticks(y);a.set_yticklabels(['A0','B','BX','B+','C10','Mask','Shuffle']);a.invert_yaxis()
    a.set_xlim(0,29);a.legend(prop=font,loc='upper center',bbox_to_anchor=(.53,-.085),frameon=False,ncol=3,handlelength=1.2,columnspacing=1)
    a.set_title('每 360 个损伤中的例数',loc='left',fontproperties=font)
    b=ax[1];b.plot([0,1],[0,1],'--',lw=1,color='#84969e')
    rr=read('evaluation/reliability.csv')
    pp=[v for v in rr if v['noise']=='main']
    need(len(pp)==5 and all(int(v['n'])==720 and int(v['bin'])==7 for v in pp),'probability')
    b.axvspan(.7,.8,color='#eff3eb')
    for i,v in enumerate(pp):
        b.scatter(float(v['mean_probability']),float(v['observed']),s=56,edgecolors='#176873',facecolors='none',linewidths=1.4)
        b.text(.055,.93-i*.07,('{:<8}   {:.4f}').format(v['method'],float(v['mean_probability'])),fontsize=9,family='monospace',color='#1d3f69')
    b.annotate('样本频率 0.50',(.75,.49),(.43,.20),fontproperties=font,arrowprops=dict(arrowstyle='->',color='#455e6e'))
    b.set(xlim=(0,1),ylim=(0,1));b.set_title('可靠性图  ·  五种输出都集中在同一箱',loc='left',fontproperties=font)
    b.set_ylabel('损伤频率',fontproperties=font);b.set_xlabel('分箱平均预测概率',fontproperties=font)
    txt(.047,.028,'十等宽箱，只画非空箱。每种输出均有 720 例落在 [0.7, 0.8)，圆圈重叠。虚线表示预测概率与频率一致。',9,'#52636d')
    fig.savefig(path('checks/reliability.png'),dpi=165)
    plt.close(fig)
def inventory():
    return sorted(p.relative_to(D).as_posix() for p in D.rglob('*') if p.is_file() and p!=D/'manifest.csv')
def verify():
    manifest=read('manifest.csv')
    need(inventory()==[r['file'] for r in manifest],'inventory')
    for r in manifest:need(hashfile(r['file'])==r['sha256'],r['file'])
    prior=obj('revision/prior.json')
    need(hashfile(prior['archive'])==prior['sha256'],'historical record')
    with ZipFile(prior['archive']) as z:
        need(set(z.namelist())==set(prior['files']),'original inventory')
        for f,h in prior['files'].items():need(sha(z.read(f))==h,f)
    for f,h in obj('evaluation/submission.json')['files'].items():need(hashfile(f)==h==prior['files'][f],f)
    for f in ('nn/model.pt','nn/train.csv','pins.json','evaluation/thresholds.csv','evaluation/submission.json','evaluation/anonymous.csv'):
        need(hashfile(f)==prior['files'][f],f)
    for k,h in obj('pins.json').items():
        f='private/raw/'+k if k.startswith(('visible/','fit/')) else k
        need(hashfile(f)==h,f)
    for k,h in obj('delta_pins.json')['files'].items():need(hashfile(k)==h,k)
    for r in read('evaluation/cases.csv'):
        v=float(r['rate'] or 'nan')
        good=r['hit']=='True' and 0<=v<=math.nextafter(.8,math.inf)
        need(good==(r['valid']=='True') and (good or r['err05']=='False'),'valid')
    counts()
    print('verified',len(manifest),'files',sum(int(r['bytes']) for r in manifest),'bytes',hashfile('manifest.csv'))

def index():
    need(hashfile('manifest.csv')==obj('revision/prior.json')['files']['manifest.csv'],'not the original index')
    ledger()
    table('manifest.csv',[dict(file=f,bytes=(D/f).stat().st_size,sha256=hashfile(f)) for f in inventory()])
    verify()

def close_receipt():
    # Append this process's own report post-timing and refresh only its affected index entries.
    # Keep the index acyclic: a log cannot contain the digest of a manifest that lists that log.
    f=max((D/'revision/logs').glob('seal_*.json'))
    t=obj(f);k=f.relative_to(D).as_posix()
    need(t['ok'] and not t['blocked'] and t['stage']=='seal','seal receipt')
    def threads(name):return '|'.join(str(v['num_threads']) for v in t[name])
    row=dict(job='seal',started=t['started'],finished=t['finished'],process=k,ok=1,
        wall_s=t['seconds'],peak_bytes=t['peak_bytes'],project_events=t['events'],blocked=t['blocked'],
        before=threads('before'),after=threads('after'),sources='|'.join(t['sources']),command=' '.join(t['command']),
        release='1.1',torch_intra='',torch_interop='')
    rows=read('resources.csv')
    need(k not in {q['process'] for q in rows},'duplicate receipt')
    table('resources.csv',rows+[row])
    incidents=read('checks/incidents.csv')
    for q in incidents:
        if q['stage']=='seal' and not q['resolved_by']:q['resolved_by']=k
    table('checks/incidents.csv',incidents)
    prior={r['file']:r for r in read('manifest.csv')}
    for name in [k,k[:-5]+'.csv','resources.csv','checks/incidents.csv']:
        prior[name]=dict(file=name,bytes=(D/name).stat().st_size,sha256=hashfile(name))
    table('manifest.csv',[prior[key] for key in sorted(prior)])

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':measured('prepare',prepare)
    elif mode=='seal':
        measured('seal',index)
        close_receipt()
        measured('verify',verify,False)
    elif mode=='verify':measured('verify',verify,False)
    else:raise ValueError(mode)
