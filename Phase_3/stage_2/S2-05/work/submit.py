def main():
    for k,v in obj('frozen.json')['rules'].items():assert sha(get(k))==v
    c=rows('node.csv')+rows('local.csv')
    assert len(c)==14784 and len({(r['id'],r['layout'],r['method']) for r in c})==14784
    assert all(int(r['alarm'])>=int(r['initial']) and (int(r['reads'])<=488 or r['layout']=='X72') for r in c)
    assert len(rows('optical_submission.csv'))==8064
    table('submitted.csv',c)
    fields='frozen.json screen_commit.json source_commit.json G_commit.json V_commit.json shortlist.csv requests.csv node.csv local.csv optical_submission.csv'.split()
    dump('submission.json',dict(at=now(),n=len(c),optical=8064,files={**{k:sha(get(k)) for k in fields},**outputs}))
