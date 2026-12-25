"""Score only after the complete two-stream submission. Time excludes transport."""
def main():
    bundle=obj('submission.json')
    assert all(sha(get(k))==h for k,h in bundle['files'].items())
    assert bundle['at']<start and obj('source_commit.json')['files']['private/truth.csv']==sha(get('private/truth.csv'))
    code('grade.py');code('optical.py')
    truth=rows('private/truth.csv');sub=rows('submitted.csv')
    res=grade(truth,sub)
    opts=scoreopt(truth,rows('optical_submission.csv'),obj('config.json')['order'],unpack(hist('profiles.npz'),'mid_mm'))
    assert len(res['screen.csv'])==77 and len(res['scored.csv'])==14784
    costs=[]
    for layout in obj('config.json')['layouts']:
        for method in (['node','local'] if layout!='X72' else ['node']):
            v=[q for q in sub if q['layout']==layout and q['method']==method]
            assert len(v)==1344
            local=method=='local'
            def count(q):return len([i for i in q['pre'].split('|') if i]) if local else 0
            nG=np.array([count(q) for q in v])
            nV=np.array([int(bool(int(q['fine']))) for q in v])
            base=864 if layout=='X72' else 288
            total=base+6*nG+150*nV
            ceiling=base+168*int(local)
            assert np.array_equal(total,[int(q['reads']) for q in v])
            assert max(total)<=ceiling and (ceiling<=488 or layout=='X72')
            row=dict(layout=layout,method=method,n=len(v),stations=72 if layout in ('Z72','X72') else 24,
                directions='Z' if layout=='Z72' else 'XYZ',components=base//4,frames=4,node_scalars=base,
                G_sites=int(nG.sum()),G_max=int(max(nG)),V_sites=int(nV.sum()),V_max=int(max(nV)),
                G_scalars=int(nG.sum()*6),V_scalars=int(nV.sum()*150),sum_reads=int(total.sum()),mean_reads=float(total.mean()),
                max_reads=int(total.max()),design_max=ceiling,cap=488,over_budget=int((total>488).sum()),
                permitted=int(ceiling<=488),site_access='unknown',installation_hours='unknown',money='unknown')
            for t in ['screen_ms','extra_ms','online_ms']:
                vms=[float(q[t]) for q in v]
                row[t+'_median'],row[t+'_p95']=np.percentile(vms,[50,95]).tolist()
            costs.append(row)
    for k,v in {**res,**opts,'budget.csv':costs}.items():table(k,v)
    dump('score_receipt.json',dict(submission=sha(get('submission.json')),time=start,files=dict(outputs),
         rows={k:len(v) for k,v in {**res,**opts,'budget.csv':costs}.items()}))
