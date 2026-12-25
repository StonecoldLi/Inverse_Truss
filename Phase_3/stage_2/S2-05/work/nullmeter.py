def ci(x,n):
    z=1.959963984540054;p=x/n;den=1+z*z/n
    mid=(p+.5*z*z/n)/den
    half=z*math.sqrt((p*(1-p)+.25*z*z/n)/n)/den
    return max(0.,mid-half),min(1.,mid+half)
def main():
    code('local.py');code('meters.py')
    # Independent null simulator uses only straight nominal extensions and lengths.
    g=unpack(read(O/'graph.npz',PINS['graph.npz']),'x length')
    boxes=load('boxes.npz');summary=[];n=10000
    data={}
    for cut in rows('cuts.csv'):
        key=cut['layout'];cases=load('null/'+key+'.npz')
        gate=cases['alarm'];assert len(gate)==n and np.array_equal(gate,cases['best']>float(cut['cut']))
        new=gate.copy();ref=np.zeros(n,dtype=bool)
        if key!='X72':
            for i in range(n):
                top=[int(t) for t in cases['top'][i] if t]
                m=len(top);j=int(cases['fine'][i])
                pre=dict(top=top,valid=True,alarm=gate[i],ll=cases['ll'][i,:m],scores=cases['score'][i,:m])
                lines=np.asarray([position(0.,0.,0.,8,i,t) for t in top])
                raw=None
                if j:
                    x=g['x'][j-1]
                    raw=precise(x,1000*x/g['length'][j-1],np.zeros(2),np.zeros(2),0.,9,i,j)
                r=infer(pre,boxes,lines,raw)
                new[i]=r['alarm'];ref[i]=r['locref']
                assert new[i]>=gate[i]
                if i%200==0:budget()
            data[key]=np.stack([gate,new,ref])
        for m,a in [('node',gate)]+([('local',new)] if key!='X72' else []):
            s=int(a.sum());lo,hi=ci(s,n)
            summary.append(dict(layout=key,method=m,n=n,alarms=s,rate=s/n,lo95=lo,hi95=hi,
                added=int((a&~gate).sum()),revoked=int((gate&~a).sum()),alarm_locref=int((ref&a).sum()) if m=='local' else '',
                over_budget=int(key=='X72')))
    pack('null/final.npz',**data);table('null_check.csv',summary)
