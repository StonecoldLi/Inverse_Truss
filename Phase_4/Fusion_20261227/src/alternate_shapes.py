"""Exploratory perturbations after seeing first harmonic injection outcome.
Test a second harmonic channel against the same cross-epoch background.
"""
from scan_injection import *
def run_variants():
    main=read(R/'scan_shape.csv')
    x={};table=[];inputs=[]
    for tag in ['22','23','24']:
        for j,p in samples(tag):
            first=detect(p,0)
            base=next(a for a in main if a['epoch']==tag and int(a['edge'])==j)
            assert abs(first['amp']-float(base['amp']))<1e-10
            twin=detect(p,0,two=True);x[tag,j]=twin
            assert twin['ok']
            inputs.append(dict(epoch=tag,edge=j,a1=twin['amp'],a2=twin['second']))
            if tag!='24':continue
            s,l,h=p
            L=float(read(R/'chords.csv')[j-1]['L22'])
            for name,phi in [('sine',np.sin(np.pi*s)),('triangle',1-abs(2*s-1)),('parabolic',4*s*(1-s)),('local',np.sin(np.pi*np.clip((s-.25)*2,0.,1.))),('double',np.sin(2*np.pi*s))]:
                for sign in [-1,1]:
                    mag=sign*L/1000
                    candidate=(s,l,h+mag*phi)
                    one=detect(candidate,0);two=detect(candidate,0,two=True)
                    origin=next(a for a in main if a['epoch']=='22'and int(a['edge'])==j)
                    table.append(dict(shape=name,edge=j,sign=sign,mag=mag,ok1=one['ok'],ok2=two['ok'],transfer_1=(one['amp']-first['amp'])/mag,transfer_2=(two['second']-twin['second'])/mag,delta=one['amp']-float(origin['amp']),delta1=two['amp']-x['22',j]['amp'],delta2=two['second']-x['22',j]['second']))
    save('shape_two_channels.csv',inputs)
    main_cut=json.loads((R/'injection.json').read_text(encoding='utf8'))['threshold']
    dist=lambda tag:[np.hypot(v['amp']-x['22',j]['amp'],v['second']-x['22',j]['second']) for (t,j),v in x.items()if t==tag]
    cut=max(dist('23'))
    for v in table:
        v.update(trigger1=int(v['ok1'] and abs(v['delta'])>main_cut),trigger2=int(v['ok2'] and np.hypot(v['delta1'],v['delta2'])>cut))
    save('variant_trials.csv',table)
    results=[]
    for key in ['sine','parabolic','triangle','local','double']:
        q=[t for t in table if t['shape']==key]
        results.append(dict(shape=key,n=len(q),valid1=sum(v['ok1']for v in q),valid2=sum(v['ok2']for v in q),trigger1=sum(v['trigger1']for v in q),trigger2=sum(v['trigger2']for v in q),coefficient_1=np.median([v['transfer_1']for v in q]),coefficient_2=np.median([v['transfer_2']for v in q]),threshold1=main_cut,threshold2=cut,natural2=sum(v>cut for v in dist('24'))))
    save('variant_summary.csv',results)
    for v in results:print(v)
if __name__=='__main__':run_variants()

