def main():
    code('nodekern.py')
    cfg=obj('config.json');model=load('nominal.npz')
    fresh=phase=='nullscreen';n=10000 if fresh else 9999
    # Source frames indexed once per physical channel; each layout receives only its slice.
    noise=rng(4 if fresh else 3).standard_normal((n,2,2,260))*model['sigma'][None,None,:,None]
    cuts={q['layout']:float(q['cut']) for q in rows('cuts.csv')} if fresh else {}
    results=[];out={}
    for key in cfg['layouts']:
        ii=model[key];matrix=make(model,key)
        vals=np.zeros(n);top=np.zeros((n,3),dtype=int);fine=np.zeros(n,dtype=int)
        scores=np.full((n,3),-np.inf);ll=np.zeros((n,3,17))
        for st in range(0,n,96):
            f=noise[st:st+96][:,:,:,ii]
            v=values(f[:,1]-f[:,0],matrix)
            for j,l in enumerate(v,st):
                pre=decide_scores(l,cuts.get(key,0.))
                vals[j]=pre['best'];k=len(pre['top'])
                top[j,:k]=pre['top'];scores[j,:k]=pre['scores'];fine[j]=pre['fine']
                if k:ll[j,:k]=pre['ll']
            budget()
        assert np.isfinite(vals).all()
        if fresh:
            pack('null/'+key+'.npz',top=top,fine=fine,score=scores,ll=ll,best=vals,alarm=(vals>cuts[key]))
        else:
            cut=max(0.,float(np.sort(vals)[9499]))
            results.append(dict(layout=key,cal=n,rank=9500,cut=cut,above=int((vals>cut).sum()),
                tied=int((vals==cut).sum()),channels=len(ii),branches=5712))
            out[key]=vals
    if not fresh:
        table('cuts.csv',results);pack('calibration.npz',**out)
