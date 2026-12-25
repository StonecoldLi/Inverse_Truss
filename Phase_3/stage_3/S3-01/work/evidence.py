"""S3-01. Offline evidence only. No original program is imported."""
import csv, hashlib, io, json, statistics as st, sys
from pathlib import Path

W = Path(__file__).resolve().parent
ROOT = W.parents[3]
P = 'Phase_3/'
ST = P+'stage_3/'
V = ST+'前期思考/'
O = 'Phase_3_审查与选题_20261225/'
S = P+'stage_2/'
R = S+'S2-06/work/'
report = '网架损伤反演_文献对照与创新建议.md'
# Explicit input list. No discovery under prior stages.
paths = {
'T': ST+'astra_phase3_stage3_todo_v1.0_20261225.md',
'prompt': ST+'astra_phase3_stage3_role_prompts_v1.0_20261225.html',
'U': P+'Phase_3_空间网架杆件损伤反演与模型修正_研究汇报详细大纲_20261225.md',
'I': V+'ver_1/idea.md', 'A': V+'ver_1/'+report,'A0': O+report,'F': O+'phase3_evidence_check.py',
'B': V+'ver_2/大纲与ver1综合审查及创新研究方案.md',
'L': V+'ver_2/Elsevier_相关文献深度对照表.md',
'V': V+'ver_2/README.md', 'P': V+'ver_2/verification_experiments.py',
'J': V+'ver_2/verification_summary.json', 'Y': V+'ver_2/cylindrical_load_envelope_audit.csv',
'Q': V+'ver_2/selective_updating_pareto.csv',
'K': S+'S2-06/key/补充决定_20261225.md',
'G': P+'stage_1/Stage1_Framework/split.csv',
'T1': P+'stage_1/astra_phase3_stage1_todo_v1.0_20261221.md',
'G4': S+'S2-04/work/gradients.csv', 'G4r': S+'S2-04/work/README.md',
'E1': S+'S2-04/work/recovery.csv','E2': S+'S2-04/work_v1_0_2/recovery.csv',
'M': S+'S2-05/work/meters.py','N': S+'S2-05/work/local.py',
'Cc': R+'continuous/README.md', 'Cg': R+'continuous/by_graph.csv','Cr': R+'continuous/by_role.csv',
'Rg': R+'restoration/by_graph.csv','Ra': R+'restoration/structure_avg.csv',
'Ch': P+'chapter4_20261225/收尾复核与第四章结构.md'}
data, log = {}, []
def export(name,rows):
    buf=io.StringIO(newline='')
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    output(name,buf.getvalue().encode('utf-8-sig'))
def output(name,raw):
    dest=W/name
    if dest.exists():
        if dest.read_bytes()!=raw: raise ValueError('版本冲突，请另存版本 '+name)
    elif '--build' in sys.argv:
        with dest.open('xb') as fp: fp.write(raw)
    else: raise FileNotFoundError(name)
for k,p in paths.items():
    file=ROOT/p
    raw=file.read_bytes()
    data[k]=raw.decode('utf-8-sig')
    log.append(dict(alias=k,path=p,mode='read-only / evidence',bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),lines=len(data[k].splitlines())))
assert data['A']==data['A0'] and log[4]['sha256']==log[5]['sha256']
def rows(k):
    return list(csv.DictReader(io.StringIO(data[k])))
def check(groups):
    owner={}
    for r in groups:
        for k in ['g','parent','geometry_id','project_id','inputs_sha']:
            key=(k,r[k])
            if owner.setdefault(key,r['fold']) != r['fold']: raise ValueError('跨折 '+k)
groups=rows('G')
assert list(map(lambda r:int(r['g']),groups))==list(range(25,55))
assert all(x['role']=='dev' for x in groups)
assert {x['g'] for x in groups if x['design']=='1'}=={'35','45'}
assert sorted([sum(x['fold']==f for x in groups) for f in ('0','1','2')])==[10]*3
check(groups)
try:
    check(groups+[dict(groups[0],g='25r',fold='1')])
except ValueError as e:
    assert str(e)=='跨折 parent'
else: raise ValueError('变体未拦截')
out=[]
for i,x in enumerate(groups,2):
    n=int(x['free_z'])
    z,xyz=(55*n+99)//100,(35*n+99)//100
    out.append(dict({k:x[k] for k in ['g','tag','parent','project_id','geometry_id','family','scale','role','inputs_sha','fold','design','members','free_z']},
                    source='G#L'+str(i),exposure='设计已见' if x['design']=='1' else '开发已见',
                    cluster=x['parent'],primary30=1,sensitivity28=1-int(x['design']),
                    cylinder10=int(int(x['g'])<35),s307=int(x['g']=='35'),s306_train=0,
                    p_Z55=z,p_XYZ35=xyz,scalars_Z55=4*z,scalars_XYZ35=12*xyz,scalars_3load_XYZ35=18*xyz))
total={k:sum(int(x[k]) for x in out) for k in ['members','free_z','p_Z55','p_XYZ35','scalars_Z55','scalars_XYZ35']}
assert [total[k] for k in ['members','p_Z55','p_XYZ35']]==[53488,7332,4672]
# ver_1 Appendix B, 1-based IDs. Check the archived tables, not a new mechanics experiment.
names=['members','Zlow','XYZlow','FULLlow','Q75low']
app={}
for ln in range(221,251):
    g,m,z,a,full,ids=[t.strip() for t in data['A'].splitlines()[ln-1].strip('|').split('|')]
    ids=[] if ids=='—' else list(map(int,ids.split('、')))
    assert len(ids)==len(set(ids)) and all(1<=i<=int(m) for i in ids)
    app[g[1:]]=dict(zip(names,map(int,[m,z,a,full,len(ids)])))
assert set(app)=={x['g'] for x in out}
for x in out: assert app[x['g']]['members']==int(x['members'])
def summarize(gs):
    return {k:sum(app[g][k] for g in gs) for k in names}
fam={f:summarize([x['g'] for x in out if x['family']==f]) for f in ['C1','C2','F1']}
fam['all']=summarize(app)
y=rows('Y')
assert len(y)==10 and {int(r['g']) for r in y}==set(range(25,35))
for row in y:
    assert all(int(row[k])==app[row['g']][t] for k,t in [('m_members','members'),('lowD_orig_WX','FULLlow'),('ver1_unweighted_blind','Q75low')])
cy={k:sum(int(r[k]) for r in y) for k in list(y[0])[2:13]}
for k in list(y[0])[13:]:
    v=[float(r[k]) for r in y]
    cy[k]=[min(v),max(v)]
j=json.loads(data['J'])['exp1_cylindrical_summary']
assert cy['ver1_in_service_env_q75']==j['ver1_in_realistic_5load_env_q75']
assert cy['lowD_swap_WY']==j['load_upper_bounds']['swap_WY']['lowD_rods_d10']
gr=[r for r in rows('G4') if r['d']=='0.05' and float(r['h'])==1.e-4 and r['branch']=='0a-P']
assert len(gr)==len({(r['g'],r['member']) for r in gr})==90
gradient=dict(n=len(gr),reverse=sum(float(r['cos'])<0 for r in gr),median_angle=st.median(float(r['angle_deg']) for r in gr))
res={}
for des in ('z_55','xyz_35'):
    def select(k):
        return [r for r in rows(k) if r['design']==des and r['mode']=='B_cont']
    def by(k):
        b=select(k)
        assert len(b)==30 and {r['g'] for r in b}==set(app)
        return {r['g']:r for r in b}
    cg,rg=by('Cg'),by('Rg')
    assert all(cg[g]['n']==rg[g]['n'] and cg[g]['unique']==rg[g]['right'] for g in app)
    ans={}
    for f in ('all','C1','C2','F1'):
        gs=[x['g'] for x in out if f in ['all',x['family']]]
        a,=[r for r in select('Ra') if r['bucket']==f]
        def avg(k):
            value=st.mean(float(rg[g][k]) for g in gs)
            assert abs(value-float(a[k]))<1.e-12
            return value
        e0,ed,eh=map(avg,['ref','H4','health_H4'])
        def rate(k):
            return [int(cg[g][k])/int(cg[g]['h' if k=='fp' else 'n']) for g in gs]
        ans[f]=dict(pre=st.mean(rate('pre')),best_pre=max(rate('pre')),R3=st.mean(rate('hit')),fp=st.mean(rate('fp')),
            both=sum(v>=.8 and u<=.05 for v,u in zip(rate('hit'),rate('fp'))),flex=avg('r'),pstar=eh/(e0-ed+eh),
            risk01=.01*ed+.99*eh,keep01=.01*e0,graphs_down_01=sum(.01*(float(rg[g]['H4'])-float(rg[g]['ref']))+.99*float(rg[g]['health_H4'])<0 for g in gs))
    ans['by_role']={r['role']:[int(r['hit']),int(r['n'])] for r in select('Cr')}
    q={r['alpha_upd_nom_pct']:r for r in rows('Q') if r['design']==des}
    ans['pilot_4_to_0.5']={k:[float(q[t][k]) for t in ['4.0','0.5']] for k in ['D_wrong_upd','D_right_upd','test_H_upd_pct','H4_damaged_um','H4_healthy_um']}
    for t in ['4.0','0.5']:
        r=q[t]
        assert abs((int(r['D_wrong_upd'])+int(r['D_right_upd']))/600-float(r['test_D_upd_pct']))<=.00005001
    res[des]=ans
known={}
for alias in ['E1','E2']:
    rec=rows(alias)
    known[alias]={}
    for m in ['zero','0a-P5','B11-S5','physics5']:
        subset=[r for r in rec if r['scope']=='known' and r['method']==m]
        assert len(subset)==360 and all(r['coverage']=='1' for r in subset)
        known[alias][m]=dict(n=360,covered=360,outside=sum(not float(x['lo'])<=float(x['d_hat'])<=float(x['hi']) for x in subset))
    pairs=[r for r in rec if r['scope']=='pair' and r['method']=='physics5']
    assert len(pairs)==120
    known[alias]['pair_pool']=[{k:r[k] for k in ['g','j','member','member2','gate']} for r in pairs if r['in_pool']=='1']
summary=dict(group_total=total,rejected_test='G25r 跨折 parent',appendix_counts=fam,ver2_counts=cy,gradient=gradient,history=res)
export('sources.csv',[r for r in log if r['alias'] not in ['E1','E2']])
export('sources_known.csv',[r for r in log if r['alias'] in ['E1','E2']])
output('known.json',(json.dumps(known,ensure_ascii=False,indent=2)+'\n').encode())
export('split.csv',out)
output('evidence.json',(json.dumps(summary,ensure_ascii=False,indent=2)+'\n').encode())
print('PASS',len(log),'sources',total,gradient)
