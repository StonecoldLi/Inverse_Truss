"""Only evaluation generator sees physical state keys, labels and noise entropy."""
def main():
    for i in G:pin(ticket('main',i))
    gen=module('generate',pin(W/'generate.py'))
    truth=[{k:r[k] for k in ('g','row','scope','member','member2','role','d','d2')}
           for r in rows(src(A,'truth.csv')) if int(r['g'])==g]
    G0,N,mu,sd,lays,stats=get_design(g)
    x=registry(g)
    archive('identity.npz',free=x['free'],node_ids=x['node_ids'],xyz_m=x['xyz_m'])
    signal,eta,labels,diag=gen.build(g,x,truth,G0,N,mu)
    archive('frames.npz',signal=signal,eta=eta)
    table('labels.csv',labels)
    dump('generation.json',dict(g=g,**diag))
