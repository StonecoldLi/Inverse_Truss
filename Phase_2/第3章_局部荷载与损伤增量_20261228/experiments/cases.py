"""Build transparent, round-trippable JSON examples from the numerical inputs."""
from bridge import *
from model_io import encode,save_case
from main_load import inputs
def save(out,name,x,labels,combinations,C,tag,description,gravity=None):
    ids={k:np.array(x[k],dtype=np.int64) for k in ('node_ids','member_ids')}
    desc=dict(parent=tag,usage=description,source='Phase 2, development or Chapter 4 nominal examples')
    obj=encode(x,ids,list(map(str,labels)),list(map(str,combinations)),C,desc,gravity)
    path=out/(name+'.json')
    save_case(path,obj);c=parse(path)
    for k in GEOM:
        if k=='length_m':assert np.allclose(x[k],c.x[k],atol=1e-14,rtol=1e-14)
        else:assert np.array_equal(x[k],c.x[k]),k
    assert np.array_equal(c.C,C)
    for k in ids:assert np.array_equal(ids[k],c.ids[k])
    return dict(name=name,tag=tag,description=description,nb=len(labels),loads=len(C),nodes=len(x['xyz_m']),bars=len(ids['member_ids']),sha=sha(path))
def run(out):
    assert_fresh(out);idx=[]
    template=parse(INPUT/'dev_C1_S5_02.json')
    for g in ['G26','G49','G53']:
        tag=BR[g]['tag']
        x,A,K=inputs(tag,INPUT/'complex')
        assert relative(template.C@x['base8'],A[:30])<1e-12
        if g in ('G26','G49'):
            idx.append(save(out,g+'_30',dict(x,F=x['base8']),template.basic,template.names,template.C,tag,
             'Eight basic actions to thirty combinations. Only D contains original bar weights.',template.gravity))
        if g in ('G49','G53'):
            pick=np.r_[42:46,54:66]
            labels=np.array(K)[pick].tolist()
            idx.append(save(out,g+'_16',dict(x,F=A[pick]),labels,labels,np.eye(16),tag,'Four existing plus twelve new spatial loads, no bar weights.'))
            # Keep the whole D basis. Cases C06/WX are the same nominal inputs as Chapter 4.
            add=[42,56,57,59]
            extra=np.array(K)[add].tolist()
            m=np.zeros((6,12));m[:2,:8]=[template.C[5],np.eye(8)[template.basic.index('W+X')]]
            m[2:,8:]=np.eye(4);names=['C06','WX',*extra]
            a=dict(x,F=np.vstack((x['base8'],A[add])))
            assert relative(m[:4]@a['F'],bridge(g,True)['F'])<1e-12
            idx.append(save(out,g+'_6',a,template.basic+extra,names,m,tag,'Known-change calculations. C06 includes weight, five other loads have no gravity coefficient.',template.gravity))
    for g in ['G108','G109']:
        x=bridge(g)
        idx.append(save(out,g+'_2',x,x['keys'],x['keys'],np.eye(2),BR[g]['tag'],'Triangle-section truss. Two action patterns. No removal of bar weights.'))
    import shutil
    for nm in ('box05_1_primary','mst625'):
        f=INPUT/(nm+'.json');case=parse(f)
        shutil.copyfile(f,out/f.name)
        idx.append(dict(name=nm,tag=nm,description='Previous released input retained byte for byte.',
         nb=len(case.basic),loads=len(case.names),nodes=len(case.x['xyz_m']),bars=len(case.x['area_m2']),sha=sha(f)))
    table(out/'index.csv',idx)
    print(len(idx),'examples, round-trip OK')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

