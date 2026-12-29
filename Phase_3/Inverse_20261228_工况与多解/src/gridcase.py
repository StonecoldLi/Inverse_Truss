"""Use the first general-double verification item to exemplify the independent G35 interface."""
from makecase import *
def gridcase():
 g=35;z=basis(frozen(g,'lean'));h=heldout(z);t=cases(z,counts(),'test')
 folder=D/'示例/网架输入';folder.mkdir(exist_ok=True,parents=True);r=R/'observed/C1'
 y=npz(r/'G35_test_Y.npz').Y;o=npz(r/'G35_test_active.npz')
 a=J(r/'G35_cuts.json')
 spec=pick(J(L/'Across.json')['designs'],key='Across_017')
 assert all(spec[k]==z.spec[k] for k in ('stations1','load_nodes1','down_kN','sigma','r','axes'))
 p=dict(input_hash=digest(ROOT/'input/G35.npz'),layout=z.spec,single=float(pick(rows(T/'Across.csv'),key=spec['key'])['threshold']),
        initial=a['initial']['cut'],active=a['active']['cut'])
 dum(folder/'校准.json',p)
 row=int(np.flatnonzero(t.typ==2)[0])
 tabobs(z,y[row],z.s,folder/'首次.csv')
 tabobs(z,o.extra[row],[o.loc[row]],folder/'补测.csv')
 ans=execute(folder/'首次.csv',folder/'补测.csv',p,35)
 assert ans['before']['request_station1']==int(z.nodes[o.loc[row]]+1)
 assert ans['after']['size']==o.size[row]
 dum(folder/'补测后.json',ans)
 print('row',row+1,ans['after']['best'],ans['bounded_after'])
 dum(folder/'事后核对.json',dict(case_row1=row+1,selected='一般双杆验证序列中第一例。',I1=t.I[row]+1,d=t.d[row],test_nodes1=z.nodes[h.points]+1))
if __name__=='__main__':gridcase()
