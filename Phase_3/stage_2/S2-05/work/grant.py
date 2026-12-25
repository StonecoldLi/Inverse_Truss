"""Meter service. Generate only the union of frozen requests, keeping separate G and V streams."""
def main():
    code('meters.py')
    isG=phase=='grantG'
    commit=obj('screen_commit.json')
    requests=rows('requests.csv');pre=rows('shortlist.csv')
    assert all(sha(get(k))==h for k,h in commit['files'].items())
    if not isG:
        assert obj('G_commit.json')['files']['G.npz']==sha(get('G.npz'))
    allowed={(int(q['id']),q['layout'],int(j),int(j==q['fine'])) for q in pre if q['layout']!='X72' for j in q['pre'].split('|') if j}
    assert len(allowed)==len(requests)
    assert allowed=={(int(q['id']),q['layout'],int(q['member']),int(q['V'])) for q in requests}
    label='G' if isG else 'V'
    keys=sorted({(int(q['id']),int(q['member'])) for q in requests if int(q[label])})
    assert len(keys)>0
    cases=rows('private/truth.csv')
    a=unpack(hist('profiles.npz'),'quarter_mm mid_mm' if isG else 'dx_mm center_ue flex_ue offset')
    if not isG:g=unpack(hist('graph.npz'),'x J length')
    values=[]
    for i,member in keys:
        j=member-1;t=cases[i];h=int(t['member'])-1
        assert int(t['id'])==i and int(t['valid'])
        same=h==j
        z=(h,int(t['di']),int(t['ri']),slice(None),1)
        angle=float(t['theta']) if same else 0.
        if isG:
            q,y=(a[k][z][0] if same else 0. for k in ('quarter_mm','mid_mm'))
            values.append(position(q,y,angle,6,i,member))
        else:
            x=g['x'][j].copy()
            if h>=0:x+=g['J'][j,h]*(a['dx_mm'][z]-g['x'][h])
            c,F,o=[a[k][z] for k in ('center_ue','flex_ue','offset')] if same else (1000*x/g['length'][j],np.zeros(2),np.zeros(2))
            values.append(precise(x,c,F,o,angle,7,i,member))
    mat=np.stack(values)
    assert np.isfinite(mat).all() and mat.shape[1:]==((3,2) if isG else (10,3,5))
    pack(label+'.npz',keys=np.array(keys),values=mat)
    dump(label+'_commit.json',dict(files=dict(outputs),at=now(),unique_keys=len(keys),requests=sum(int(q[label]) for q in requests),
         screen_sha=sha(get('screen_commit.json'))))
