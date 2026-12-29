"""MAPDL virtual intervention on the *lab* topology. No physical load prescription."""
from common import *
import os,sys,shutil,subprocess,tempfile
from itertools import combinations
from modal import library
top=[1]+list(range(2,21,2))
low=list(range(3,20,2))
xyz={v:(j*.5,0.,0.) for j,v in enumerate(top)}
xyz.update({v:((j+1)*.5,0.,-.5) for j,v in enumerate(low)})
bars={}
for j in range(10):
    if j==0:bars[2]=(1,2)
    else:bars[4*j]=(top[j],top[j+1])
for j in range(8):bars[6+4*j]=(low[j],low[j+1])
for j in range(9):bars[3+4*j]=(low[j],top[j+1])
for j in range(5):bars[1+4*j]=(top[j],low[j])
for j in range(5,10):bars[1+4*j]=(top[j+1],low[j-1])
assert sorted(bars)==list(range(1,38)) and [bars[m] for m in [10,16,28]]==[(5,7),(8,10),(14,16)]
states=[(0,0,0)]+[tuple(s if i==j else 0 for i in range(3)) for j in range(3) for s in range(1,7)]
cand=[10,16,28]
def deck():
    c=['FINISH','/CLEAR,NOSTART','/FILNAME,trussqa']
    for case,key in enumerate(states):
        c+=['/PREP7','ALLSEL,ALL']+(['EDELE,ALL','NDELE,ALL'] if case else [])
        if not case:c+=['MP,EX,1,2.1E11','MP,DENS,1,7850','MP,PRXY,1,.30']
        c+=['ET,1,BEAM188','KEYOPT,1,3,3','ET,2,MASS21','KEYOPT,2,3,2','R,2,.075','R,3,1.0']
        for i,h in enumerate([.01,.0095,.009,.008],1):
            c+=[f'SECTYPE,{i},BEAM,RECT',f'SECDATA,.03,{h}']
        for i,(x,y,z) in xyz.items():c.append(f'N,{i},{x},{y},{z}')
        c+=['TYPE,1','MAT,1']
        for r,(i,j) in sorted(bars.items()):
            s=key[cand.index(r)] if r in cand else 0
            c+=['SECNUM,'+str(s-2 if s>=4 else 1)]
            if r in cand:
                # equal discretization of all three exchangeable chords, including the healthy state
                x,y,z=(np.array(xyz[i])+xyz[j])/2
                if 0<s<4:z-=[0,.0005,.001,.0025][s]
                c.extend([f'N,{100+r},{x},{y},{z}',f'EN,{r},{i},{100+r}',f'EN,{100+r},{100+r},{j}'])
            else:c.append(f'EN,{r},{i},{j}')
        c+=['TYPE,2','REAL,2']+[f'EN,{200+i},{i}'for i in range(1,21)]
        c+=['REAL,3']+[f'EN,{300+i},{i}'for i in top[1:-1]]
        c+=['D,ALL,UY,0','D,ALL,ROTX,0','D,ALL,ROTZ,0','D,1,UX,0','D,1,UZ,0','D,20,UZ,0','FINISH','/SOLU','ANTYPE,STATIC,NEW','PSTRES,OFF','ACEL,0,0,0','NLGEOM,OFF','OUTRES,ALL,ALL']
        for t,node in enumerate(top[1:-1],1):c+=['FDELE,ALL,ALL',f'F,{node},FZ,-100',f'TIME,{t}','SOLVE']
        c+=['FINISH','/POST1','*CFOPEN,labu,txt,,APPEND']
        for t in range(1,10):
            c+=[f'SET,{t}']
            # all nodes for reciprocity checks
            for m in [*range(1,21),110,116,128]:
                c+=[f'*GET,VX,NODE,{m},U,X',f'*GET,VZ,NODE,{m},U,Z','*VWRITE,VX,VZ','(2E25.16)']
            c+=['*GET,R1,NODE,1,RF,FZ','*GET,R2,NODE,20,RF,FZ','*VWRITE,R1,R2','(2E25.16)']
        c+=['*CFCLOS','FINISH','/SOLU','ANTYPE,STATIC,NEW','FDELE,ALL,ALL','ACEL,0,0,9.8','PSTRES,ON','SOLVE','FINISH','/SOLU','ANTYPE,MODAL,NEW','MODOPT,LANB,10','MXPAND,10,,,YES','PSTRES,ON','SOLVE','FINISH','/POST1','SET,1,1','*GET,FREQI,ACTIVE,0,SET,FREQ','*CFOPEN,labf,txt,,APPEND','*VWRITE,FREQI','(E25.16)','*CFCLOS','FINISH']
    (R/'labqa.inp').write_text('\n'.join(c+['/EXIT,NOSAVE'])+'\n',encoding='ascii')
def run():
    exe=Path(r'D:\Program Files\ANSYS Inc\v212\ansys\bin\winx64\ANSYS212.exe')
    with tempfile.TemporaryDirectory(prefix='p4labqa_',ignore_cleanup_errors=True) as temp:
        p=Path(temp)
        shutil.copyfile(R/'labqa.inp',p/'job.inp')
        r=subprocess.run([str(exe),'-b','-smp','-np','1','-j','trussqa','-i','job.inp','-o','job.out'],cwd=p,env=os.environ.copy(),timeout=300,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if (p/'job.out').exists():shutil.copyfile(p/'job.out',W/'lab_apdl.out')
        if r.returncode:raise RuntimeError((r.returncode,r.stdout[-300:],r.stderr[-300:]))
        for v in ['labf','labu']:shutil.copyfile(p/(v+'.txt'),R/(v+'.txt'))
def summarize():
    x=np.loadtxt(R/'labu.txt').reshape(19,9,24,2)
    freq=np.loadtxt(R/'labf.txt')
    z=x[:,:,:23,1]*1e6;u=x[:,:,:23,0]*1e6
    m=z[:,:,np.asarray(top[1:-1])-1]
    lib=library();old=np.array([lib[k][0] for k in states])
    print('modal',np.c_[old,freq,freq-old][:8])
    checks=dict(n=19,force_error_N=abs(x[:,:,23].sum(axis=-1)-100).max(),reciprocity_um=abs(m-m.transpose(0,2,1)).max(),boundary_um=max(abs(z[:,:,[0,19]]).max(),abs(u[:,:,0]).max()),max_freq_diff_Hz=abs(freq-old).max(),max_UZ_um=abs(z).max())
    report('lab_qa.json',checks);print(checks)
    assert checks['force_error_N']<1e-4 and checks['reciprocity_um']<1e-5 and checks['boundary_um']<1e-8
    s=z[:,:,np.array([18,14,10,6,2])-1]
    end=[];bend=[]
    for i,r in enumerate(cand):
        a,b=bars[r]
        end.append(u[:,:,b-1]-u[:,:,a-1])
        bend.append(z[:,:,20+i]-.5*(z[:,:,b-1]+z[:,:,a-1]))
    end,bend=[np.stack(t,axis=2) for t in [end,bend]]
    channels=['u18','u14','u10','u6','u2','end10','end16','end28','mid10','mid16','mid28']
    signal=np.concatenate([s,end,bend],axis=2)
    out=[]
    for i,key in enumerate(states):
        for n,node in enumerate(top[1:-1]):
            out.append(dict(id=i,key='|'.join(map(str,key)),load_node=node,Hz=freq[i],Hz_old=old[i],**dict(zip(channels,signal[i,n]-signal[0,n]))))
    save('lab_static_um.csv',out)
    # focus on B2.5 or S20, compare all 7 classes. In each class test the other 2 levels separately.
    options=[]
    for name,cols in [('nodes',range(5)),('ends',range(5,8)),('sag',range(8,11)),('combined',range(11))]:
        for count in [1,2]:
            for sel in combinations(range(9),count):
                z0=signal[:,sel][:,:,list(cols)].reshape(19,-1)
                for group,sub in [('high',np.arange(0,19,3)),('all',np.arange(19))]:
                    q=z0[sub];ii,jj=np.triu_indices(len(sub),1)
                    sep=np.linalg.norm(q[ii]-q[jj],axis=1)
                    k=sep.argmin()
                    options.append(dict(channels=name,n_load=count,load_nodes='|'.join(str(top[j+1]) for j in sel),levels=group,channels_per_load=len(list(cols)),min_um=sep[k],pair_a=sub[ii[k]],pair_b=sub[jj[k]],median_um=np.median(sep),max_um=sep.max(),min_div_sqrt2=sep[k]/np.sqrt(2)))
    save('lab_design.csv',options)
    for name in ['nodes','ends','sag','combined']:
        for count in [1,2]:
            rows=[r for r in options if r['channels']==name and r['n_load']==count and r['levels']=='high']
            print(name,count,max(rows,key=lambda v:v['min_um']))
    save('lab_links.csv',[dict(bar=i,i=j,k=k)for i,(j,k)in sorted(bars.items())])
if __name__=='__main__':
    deck()
    if '--ansys' in sys.argv:run()
    summarize()
