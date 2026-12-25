"""Only reads the preselected specimen. SI units."""
def num(x):return format(float(x),'.16g')
def generate(v,trial):
    assert v['tag']=='dev_C2_S1_01' and v['selection']=='peak_beta_C06'
    L,D0,t,E,rho,nu,A,I,Pcr=[float(v[k]) for k in 'L D t E rho nu A I Pcr'.split()]
    assert np.allclose([math.pi*(D0**2-(D0-2*t)**2)/4,math.pi*(D0**4-(D0-2*t)**4)/64,math.pi**2*E*I/L**2],[A,I,Pcr],rtol=1e-12,atol=0)
    loads={'C06':float(v['N_C06']),'C15':-.15*Pcr,'T15':.15*Pcr}
    conditions=[]
    for n,rigid in [(16,False),(64,False),(64,True)]:
        for r in ([.002] if rigid else [0.,.002]):
            for d in (0.,.25):
                for load,N in loads.items():
                    conditions.append(dict(member=v['member'],segments=n,shear='100EA' if rigid else 'default',ratio=r,d=d,load=load,N=N))
    assert len(conditions)==30
    if trial:conditions=[conditions[9]]
    specs=[];text=[]
    for k,c in enumerate(conditions,1):
        tag=f'{k:02d}'
        n=c['segments'];E1=E*(1-c['d']);r=c['ratio']
        high=c['shear']=='100EA'
        shear=100*E1*A if high else 0.
        spec=dict(case=tag,**c,L=L,D=D0,t=t,E=E1,nu=nu,rho=rho,A=A,I=I,shear_override=shear)
        specs.append(spec)
        q=['FINISH','/CLEAR,NOSTART','/GOPR',f'/COM,T05ASTART {tag}',
           '/PREP7','/UNITS,SI','ET,1,BEAM188','KEYOPT,1,2,1','KEYOPT,1,3,3',
           'MP,EX,1,'+num(E1),'MP,PRXY,1,'+num(nu),'MP,DENS,1,'+num(rho),
           'SECTYPE,1,BEAM,CTUBE',f'SECDATA,{num(D0/2-t)},{num(D0/2)},64']
        if high:q+=[f'SECCONTROL,{num(shear)},,{num(shear)}']
        q+=['SECNUM,1','MAT,1','TYPE,1','SLIST,1','/NOPR']
        for j in range(n+1):
            x=num(j*L/n);y=num(r*L*math.sin(math.pi*j/n) if 0<j<n else 0.)
            q.append(f'N,{j+1},{x},{y},0')
            if j<n:q.append(f'N,{1001+j},{x},{y},1')
        for j in range(1,n+1):q.append(f'EN,{j},{j},{j+1},{1000+j}')
        q+=['/GOPR',f'NSEL,S,NODE,,1,{n+1}','D,ALL,UZ,0','D,ALL,ROTX,0','D,ALL,ROTY,0',
            'D,1,UX,0','D,1,UY,0',f'D,{n+1},UY,0','ALLSEL,ALL',
            f'F,{n+1},FX,{num(c["N"])}','DLIST,ALL','FLIST,ALL',
            '*GET,qem,EX,1,TEMP,0','*GET,qrho,DENS,1,TEMP,0',
            '*GET,qa,SECP,1,PROP,AREA','*GET,qi,SECP,1,PROP,IZZ',
            '*GET,qsh,SECP,1,PROP,TXY','*GET,qtyp,ETYP,1,ATTR,ENAM',
            '*GET,qk2,ETYP,1,ATTR,KOP2','*GET,qk3,ETYP,1,ATTR,KOP3',
            '*GET,qnel,ELEM,0,COUNT',f'*GET,qf,NODE,{n+1},F,FX',
            f'*CFOPEN,hash{tag},txt','*VWRITE,qem,qrho,qa,qi,qsh','(5E25.16)',
            '*VWRITE,qtyp,qk2,qk3,qnel,qf','(5E25.16)','*CFCLOS','FINISH',
            '/SOLU','ANTYPE,STATIC','NLGEOM,ON','NROPT,FULL','AUTOTS,OFF','NSUBST,16,16,16',
            'TIME,1','KBC,0','NEQIT,50','CNVTOL,F,,1E-7,2,50000','CNVTOL,M,,1E-7,2,100',
            'OUTRES,ALL,LAST','SOLVE','FINISH','/POST1','SET,LAST',
            '*GET,qtime,ACTIVE,0,SET,TIME','*GET,qstep,ACTIVE,0,SET,SBST',
            '*GET,qrx,NODE,1,RF,FX','*GET,qry,NODE,1,RF,FY',f'*GET,qby,NODE,{n+1},RF,FY',
            f'*CFOPEN,end{tag},txt','*VWRITE,qtime,qstep,qrx,qry,qby','(5E25.16)','*CFCLOS',
            f'*CFOPEN,field{tag},txt',f'*DO,qj,1,{n+1}','*GET,qr,NODE,qj,ROT,Z',
            '*VWRITE,qj,NX(qj),NY(qj),UX(qj),UY(qj),qr','(F3.0,5E24.15)','*ENDDO','*CFCLOS',
            'ETABLE,exi,SMISC,7','ETABLE,exj,SMISC,20','ETABLE,kzi,SMISC,9','ETABLE,kzj,SMISC,22',
            f'*CFOPEN,meas{tag},txt',f'*DO,qj,1,{n}','*GET,qxi,ELEM,qj,ETAB,exi',
            '*GET,qxj,ELEM,qj,ETAB,exj','*GET,qzi,ELEM,qj,ETAB,kzi','*GET,qzj,ELEM,qj,ETAB,kzj',
            '*VWRITE,qj,qxi,qxj,qzi,qzj','(F3.0,4E25.16)','*ENDDO','*CFCLOS',
            'FINISH',f'/COM,T05AEND {tag}']
        text+=q
    text+=['/EXIT,NOSAVE','']
    assert all(len(line)<128 and line.isascii() for line in text)
    return specs,'\n'.join(text).encode('ascii')
