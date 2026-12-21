"""Action server returns only observations that were explicitly requested."""
from packet import *
def main():
    issued=obj('requests/issued.json');pins={};generation=obj('private/generation.json')
    for g in G:
        x=trusted(g);act=actions(x);p=psize(x);m=len(x['rho'])
        for key in names(g)[2:]:
            need(hashfile('requests/'+key+'.npz')==issued['files'][key],'request')
            a=data('requests/'+key+'.npz')['action'];active=np.flatnonzero(a[:,0]>=0)
            need((a>=-1).all() and (a<len(act)).all() and np.all((a>=0)==(a[:,:1]>=0)),'cost')
            need((a[active,2]>=len(act)-2*p).all(),'repeat request')
            for v in (g,key):need(hashfile('private/'+v+'.npz')==generation['sha'][v+'.npz'],'generation digest')
            resp=data('private/'+g+'.npz')['responses']
            y=data('private/'+key+'.npz');ix=y['ix'];rep=y['rep']
            need(len(a)==len(ix),'match')
            # Paired innovations for this new scalar. Never reuse the first baseline.
            seed=streams(g,4);cal=seed.normal(size=(512,2))
            ids=np.where(ix<4*m,ix%m*4+rep,4*m+rep)
            z=(cal if key.endswith('cal') else seed.normal(size=(4*m+512,2))[ids])[active]
            for j,lab in enumerate(('pick','random','repeat')):
                sel=a[active,j];r,l=np.array([c[:2] for c in act])[sel].T
                sigma=scales(x,spec(key,x)[0])[l]
                base=x['base'][r,l]+z[:,0]*sigma;cur=resp[ix[active],r,l]+z[:,1]*sigma
                mask=np.ones(len(active),bool)
                v=dict(ix=active,action=sel,node=x['node_ids'][x['pick'][r]],load=np.array(loads)[l],sigma=sigma,
                       baseline=base,current=cur,base_valid=mask,current_valid=mask)
                name=key+'_'+lab
                save('visible/'+name+'.npz',**v);pins[name]=seal(v)
    dump('visible/supplement.json',pins)
    return dict(requests=hashfile('requests/issued.json'),returned=hashfile('visible/supplement.json'))
