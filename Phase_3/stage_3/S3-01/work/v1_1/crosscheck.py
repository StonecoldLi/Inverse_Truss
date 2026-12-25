"""Read archived tables and source text only. Review graph means remain secondary evidence."""
from pathlib import Path
import csv, json, sys

D = Path(__file__).resolve().parent
ROOT = D.parents[4]
V = ROOT/'Phase_3/stage_3/前期思考/ver_2'
R = D.parent.parent/'review'
def need(ok, context):
    if not ok:
        raise ValueError(context)
def read(p):
    return p.read_text(encoding='utf-8-sig')
def table(p):
    return list(csv.DictReader(read(p).splitlines()))

def main():
    e = table(ROOT/'Phase_3/stage_2/S2-04/work_v1_0_2/endpoint_changes.csv')[0]
    old = table(D.parent/'45endpoints.csv')[0]
    for key in ('group','g','j','method','old_hi','new_hi'):
        need(e[key]==old[key], 'endpoint '+key)
    need((old['v101_line'],old['v102_line'],old['changes_line'],e['old_hi'])==
         ('35','35','2','0.8000000000000002'),'L48')
    y = table(V/'cylindrical_load_envelope_audit.csv')
    total = json.loads(read(V/'verification_summary.json'))['exp1_cylindrical_summary']
    need([int(r['g']) for r in y]==list(range(25,35)), 'cylinder IDs')
    need(sum(int(r['ver1_unweighted_blind']) for r in y)==total['ver1_unweighted_blind_99']==99,'count')
    need(sum(int(r['ver1_in_service_env_q75']) for r in y)==total['ver1_in_realistic_5load_env_q75']==3,'intersection')
    g = y[8]
    need((g['ver1_unweighted_blind'],g['ver1_in_service_env_q75'])==('9','0'), 'G33')
    py = read(V/'verification_experiments.py').splitlines()
    need('np.median(ret)' in py[264] and 'S_env >= q75_env' in py[241], 'G33 fields')
    data = dict(version='1.1', changes_L2=e, G33_L10=g, G33_limit='归档给出计数与投影保留率，未据此倒推逐杆排名。')
    # Bind the algebra in outline_delta to named source expressions. No import or execution.
    snippets = {
        'Phase_2/stage_2/03/ops.py':{101:'1-k/state',108:'att.sum(1',110:'(1-d[:,None])',
           111:'np.ones(n),a,b,h,a*b,(a*a+b*b)-.75,att,msg/degree',124:'pool=pool/P',
           142:'G["free"]',143:'G["pool"].T@z.reshape(len(z),-1,3)'},
        'Phase_2/stage_3/03/model03.py':{101:'Z[:,x',115:'Z*factor',149:'o.code(G,F)',154:'features(x,F',155:'pred[q]+='},
        'Phase_3/stage_1/T03-B/proxy/frozen.py':{22:'o.code(g,F)',26:'model.prediction',171:'cache1+=local_map'}
    }
    for path, items in snippets.items():
        lines = read(ROOT/path).splitlines()
        for line, token in items.items():
            need(token in lines[line-1], f'{path} L{line}')
    data['source_anchors'] = snippets
    data['rank_scope'] = '静态公式定位。精确实数下单载全局分支 42 个输出，秩至多 39，d 全零时至多 36。未测数值秩。'
    q = table(V/'selective_updating_pareto.csv')
    ind = json.loads(read(R/'independent_audit.json'))['s206']['two_threshold_sample_vs_graph']
    rows = {}
    for design,numbers in [('z_55',(2,5)),('xyz_35',(9,12))]:
        out = []
        for pct,ln in zip(('4.0','0.5'), numbers):
            a, b = q[ln-2], ind[design][pct]
            need((a['design'],a['alpha_upd_nom_pct'])==(design,pct), 'update key')
            need(b['rank1']==(57600 if pct=='4.0' else 59700), 'rank')
            for c in ('right','wrong'):
                need(int(a['D_'+c+'_upd'])==b['D_'+c],c)
            for col,key,digits in [('tau_upd','tau',6),('H4_damaged_um','sample_H4_D',6),
                                   ('H4_healthy_um','sample_H4_H',6),('Ed_damaged','sample_Ed_D',6),
                                   ('p_star_H4_pct','sample_pstar_pct',4)]:
                need(float(a[col])==round(b[key],digits), col)
            need(float(a['test_H_upd_pct'])==round(b['H_upd']/600.,4),'H update')
            need(float(a['test_D_upd_pct'])==round((b['D_right']+b['D_wrong'])/600.,4),'D update')
            out.append(dict(Q_line=ln, nominal_pct=pct, **b))
        x,z = out
        need(z['D_right']-x['D_right']==-875 and z['D_wrong']<x['D_wrong'],'tradeoff')
        for k in ('sample_H4_D','graph_H4_D'):
            need((z[k]>x[k])==(design=='z_55'),'H4 sign')
        rows[design]=dict(rows=out,delta_right=z['D_right']-x['D_right'],delta_wrong=z['D_wrong']-x['D_wrong'])
    data['thresholds'] = rows
    data['scope'] = 'Q 逐样本汇总与独审附件交叉核对。图等权数取自独审附件 s206.two_threshold_sample_vs_graph，未回放个案。'
    raw = (json.dumps(data,ensure_ascii=False,indent=2)+'\n').encode()
    p = D/'crosscheck.json'
    if '--build' in sys.argv and not p.exists():
        with p.open('xb') as f:
            f.write(raw)
    need(p.read_bytes()==raw,'crosscheck')
    print('PASS endpoint_changes L2, G33 counts, code anchors, four pilot rows')
if __name__=='__main__':
    main()
