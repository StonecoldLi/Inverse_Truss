"""Build case-level tables by direct joins of the individual prediction/verification files.
Only the standard library is used. No pandas summary or manuscript numbers are used as input.
"""
from pathlib import Path
from collections import defaultdict, Counter
import math,csv,argparse,statistics as st
P=Path(__file__).resolve().parents[1]
D=P/'results'
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as fp:yield from csv.DictReader(fp)
def save(out,title,items):
    out.mkdir(parents=True,exist_ok=True)
    with (out/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,list(items[0]));writer.writeheader();writer.writerows(items)
    print(title,len(items),flush=True)
def num(v):return format(v,'.12g')
def pc(v):return num(100*float(v))
def ym(b):return '通过' if b else '超限'
def split(k):return int(k[1:])
def local(out):
    code={z['tag']:z['g'] for z in rows0()}
    data=defaultdict(dict)
    def insert(k,z,label):
        assert label not in data[k]
        er=[float(z[s]) for s in 'uNR']
        assert abs(st.mean(er)-float(z['E']))<1.e-11
        joint=max(er)<=.02 and min(float(z[s+'_r2']) for s in 'uNR')>=.99
        assert int(joint)==int(z['joint'])
        data[k][label]=z
    for z in rows('load/scores'):
        j=int(z['slot'])
        if j in range(42,46) or j in range(54,66):
            if z['arm'] in ['GNN','Aug','F24','F24x4']:
                insert((code[z['tag']],j),z,z['arm']+z['seed'])
    for z in rows('bounded_test/scores'):
        j=int(z['slot'])
        if z['group'] in ('orig_ID','orig_large') and (j in range(42,46) or j in range(54,66)):
            if z['arm'] in ('standard','weights'):
                insert((code[z['model']],j),z,z['arm']+z['step'])
    assert len(data)==480
    result=[];check=Counter();by=defaultdict(list)
    for (g,j),q in sorted(data.items(),key=lambda a:(split(a[0][0]),a[0][1])):
        assert len({z['key'] for z in q.values()})==1 and len(q)==12,(g,j,q.keys())
        a,b=q['standard1'],q['weights1']
        title=b['key'];row=dict(结构=g,模型=a['model'],工况=title,来源='原局部载' if j<46 else '新增复杂载',
            有界一次位移误差_百分数=pc(b['u']),有界一次轴力误差_百分数=pc(b['N']),有界一次反力误差_百分数=pc(b['R']),
            有界一次最低决定系数=min(float(b[k+'_r2']) for k in 'uNR'))
        for method,label in [('GNN11','图网络11'),('GNN29','图网络29'),('GNN47','图网络47'),('Aug0','增广基'),
            ('F240','初次拟合'),('F24x40','初次拟合四次'),('standard1','常规一次'),('weights1','有界一次'),
            ('standard2','常规两次'),('weights2','有界两次'),('weights4','有界四次')]:
            v=q[method];check[method]+=int(v['joint'])
            row[label+'_综合误差_百分数']=pc(v['E']);row[label+'_联合']=ym(int(v['joint']))
        row['常规一次压力低估_N']=num(float(a['B_kN'])*1000);row['有界一次压力低估_N']=num(float(b['B_kN'])*1000)
        by[g].append([float(a['E'])-float(b['E']),float(a['B_kN'])-float(b['B_kN'])])
        result.append(row)
    assert check['GNN11']==check['GNN29']==check['GNN47']==check['Aug0']==0
    assert check['F240']==403 and check['standard1']==check['weights1']==480
    assert sum(sum(v[0] for v in vv)>0 for vv in by.values())==23
    assert sum(sum(v[1] for v in vv)<0 for vv in by.values())==25
    save(out,'21_局部荷载逐项对照480例',result)
def rows0():
    with (P/'inputs/bridge/index.csv').open(encoding='utf-8-sig',newline='') as fp:yield from csv.DictReader(fp)
def increments(out):
    def key(q):return q['g'],q['slot'],q['level'],q['key']
    bank=defaultdict(dict);sets=Counter()
    for r in rows('bounded_test/states'):
        assert r['step'] not in bank[key(r)]
        bank[key(r)][r['step']]=r
    assert len(bank)==12750
    result=[]
    for r in sorted(rows0(),key=lambda z:split(z['g'])):
        for z in rows('arithmetic/models/'+r['g']):
            q=bank.pop(key(z));a=q['4']
            assert z['members']==a['members'] and z['d']==a['d'] and len(q)==3
            flags=[]
            for s,limit in zip('uNR',[1.e-12,1.e-6,1.e-6]):
                hit=float(a[s+'_norm'])>max(limit,float(a[s+'0'])*1.e-9)
                assert int(hit)==int(z[s+'_active'])==int(a[s+'_active'])
                flags.append(hit)
            active=all(flags);sets['active']+=active
            row=dict(结构=z['g'],荷载=z['key'],外力方式='G' if z['key']=='C06_G' else 'M',
                杆组={'single':'单杆','near':'共节点两杆','far':'远隔两杆','four':'四杆'}[z['pattern']],
                组序=z['slot'],杆号=z['members'],各杆折减率_小数=z['d'],
                位移增量范数_m=num(float(a['u_norm'])),轴力增量范数_N=num(float(a['N_norm'])),反力增量范数_N=num(float(a['R_norm'])),
                微弱通道='、'.join(s for s,t in zip(('位移','轴力','反力'),flags) if not t) or '无')
            for t,label in [('1','一次'),('2','两次'),('4','四次')]:
                if active:
                    v=max(float(q[t][s+'_rel']) for s in 'uNR')
                    sets['pass'+t]+=v<=.02
                row['有界'+label+'_最大相对差_百分数']=pc(v) if active else ''
                row['有界'+label+'_相对2百分数检查']=ym(v<=.02) if active else '含微弱项'
            for s,name,unit in zip('uNR',['位移','轴力','反力'],['m','N','N']):
                row['有界四次_'+name+'绝对差上界_'+unit]=z[s+'_graph4_abs_max']
            for method,name in [('graph4','有界四次'),('update','双精度更新'),('refined','改进残差')]:
                if active:
                    v=max(float(z[s+'_'+method+'_max']) for s in 'uNR')
                    assert (v<=1.e-7)==all(z[s+'_'+method+'_tight']=='1' for s in 'uNR')
                    sets[method]+=v<=1.e-7
                row[name+'_三通道最大相对误差上界']=v if active else ''
                row[name+'_相对差不超过一千万分之一']=ym(v<=1.e-7) if active else '含微弱项'
            result.append(row)
    assert not bank and len(result)==12750
    assert [sets[k] for k in ('active','pass1','pass2','pass4','graph4','update','refined')]==[11898,10309,11770,11898,11752,11891,11898],sets
    save(out,'22_局部损伤增量逐项对照12750例',result)


def joint(out):
    result=[];counts=Counter();all_arms=Counter()
    dic={row['g']:row for row in rows('columns_cases/models') if row['arm']=='trained2' and row['seed']=='0'}
    assert len(dic)==30
    for g,m in sorted(dic.items(),key=lambda a:split(a[0])):
        sig=lambda q:(q['kind'],q['mode'],q['row'])
        bank=defaultdict(dict);node=defaultdict(list)
        for q in rows('joint_cases/forces/'+g):node[q['kind'],q['row']].append(q['node'])
        for q in rows('joint_cases/scores/'+g):
            if q['arm'] in ('direct','network','stations','other','aligned'):
                bank[sig(q)][q['arm']+q['seed']]=q
        for q in rows('columns_cases/scores/'+g):
            if q['arm'] in ('trained1','trained2','trained4'):bank[sig(q)][q['arm']]=q
        for q in rows('transfer_audit/models/'+g):
            if q['arm']=='trained2_0':bank[sig(q)]['checked']=q
        assert len(bank)==384
        for q in rows('joint_cases/choices/'+g):
            k=sig(q);b=bank.pop(k);assert len(b)==11,(k,b.keys())
            a=b['trained2'];chk=b['checked']
            assert float(a['rel'])<=.02 and float(a['delta_error_um'])<=.01
            assert chk['active']==chk['rel']==chk['delta']=='1' and chk['disagreement']=='0'
            assert int(chk['Jpass'])==int(a['Jac_active'])==int(a['Jac_pass']) and int(chk['Jweak'])+int(chk['Jpass'])==12
            assert float(chk['rel_high'])<.000479 and float(chk['Jrel_high'])<.000673
            assert (float(a['total_error_um'])<=.01)==(chk['after']=='1')
            counts['after']+=int(chk['after']=='1');counts['j']+=int(chk['Jpass'])
            row=dict(结构=g,局部力={'pair':'反向力对','point':'单点','patch':'邻近八点','scattered':'离散三十二点'}[k[0]],
                 力类代号=k[0],背景及自重=k[1],组内序号=k[2],局部力节点=' '.join(node[k[0],k[2]]),
                 C06系数=q['c06'],WX系数=q['wx'],测点节点=m['nodes'],候选杆=m['members'],折减杆=q['bar'],折减率_小数=q['loss'],
                 重装增量范数_微米=num(float(a['actual_um'])),有界两次增量范数_微米=num(float(a['predicted_um'])),
                 受损总位移最大差_微米=num(float(a['total_error_um'])),受损总位移绝对检查=ym(chk['after']=='1'),
                 增量最大分量差_微米=num(float(a['delta_error_um'])),增量相对差_百分数=pc(a['rel']),
                 增量相对误差上界=chk['rel_high'],非微弱导数列=int(chk['Jactive']),导数达标列=int(chk['Jpass']),微弱导数列=int(chk['Jweak']),
                 导数相对误差上界=chk['Jrel_high'],导数核验按候选杆顺序=''.join({'+':'通','-':'超','w':'微','?':'疑'}[ch] for ch in chk['J_by_candidate']))
            for arm,name in [('stations0','只用测点'),('other0','无关杆'),('network11','图网络11'),('network29','图网络29'),
                ('network47','图网络47'),('aligned0','对应杆'),('trained1','有界一次'),('trained2','有界两次'),('trained4','有界四次')]:
                passed=float(b[arm]['rel'])<=.02
                assert passed==bool(int(b[arm]['accept_rel']))
                all_arms[arm]+=passed
                row[name+'_增量相对检查']=ym(passed)
            row['力分量来源']='results/joint_cases/forces/'+g+'.csv'
            result.append(row)
        assert not bank
    assert len(result)==11520 and counts['j']==117447 and counts['after']==9938,counts
    assert [all_arms[k] for k in ('stations0','other0','network11','network29','network47','aligned0','trained2','trained4')]==[16,12,17,14,17,11520,11520,11520],all_arms
    save(out,'23_换载与四杆折减逐项对照11520例',result)
def run(out):
    local(out);increments(out);joint(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)

