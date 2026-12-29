"""Recheck the historical G35 software interface from exported SI text.
No licensed software is launched. No model fitting or threshold tuning.
"""
import shutil
from inverse import *
from average_frames import write
here=Path(__file__).resolve().parents[1]
raw=here/'software_cases/ansys_G35'
data=here/'handoff'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def decode(path,n):
    a=np.loadtxt(path,dtype=float)
    check(a.shape[0]==n and np.array_equal(a[:,0],np.arange(1,n+1)) and np.isfinite(a).all(),'indexed result error')
    return a[:,1:]
def submit(dest):
    src=raw/'observed'
    folder=data/'models/G35'
    x=read(folder/'model.json')
    s=Structure(x)
    cal=read(folder/'calibration.json')
    blank=csv_in(folder/'readings_template.csv')
    check(fingerprint(x,blank)==cal['fingerprint'],'channel mismatch')
    ids=decode(src/'elem00.txt',len(s.c))
    xyz=decode(src/'xyz01.txt',s.n)
    check(np.array_equal(ids[:,:2],s.c+1) and np.max(abs(xyz-s.x))<1e-11,'nominal geometry')
    # Only displacement channels plus nominal indices and rules are read by submit.
    U=[decode(src/f'u{i:02}.txt',s.n) for i in range(1,15)]
    result=[]
    for j in range(0,14,2):
        rows=[]
        for b in blank:
            l=['C06','WX'].index(b['load'])
            i=int(b['id1'])-1;a='XYZ'.index(b['axis'])
            rows.append(dict(b,healthy=U[l][i,a]*1e6,current=U[j+l][i,a]*1e6))
        case=dest/f'step_{j+1:02d}'
        case.mkdir()
        for n in ['calibration.json','model.json']:shutil.copyfile(folder/n,case/n)
        write(rows,case/'readings.csv')
        out=infer(s,x,rows,cal,supplement=False)
        ar,y=s.channels(rows)
        pr=ar.score(y,return_moments=False)
        save(case/'prediction.json',out)
        result.append(dict(k=j+1,score=out['score'],leader=pr['leader'],alarm=int(out['alarm']),
            issued=' '.join(str(t['member1']) for t in out['suspects']),write=out['write_member1'] or '',
            prediction_sha256=digest(case/'prediction.json')))
    write(result,dest/'submitted.csv')
    save(dest/'receipt.json',dict(action=digest(dest/'submitted.csv'),mask=cal['fingerprint']))
def grade(dest):
    # Only read the state key, published answers and bar outputs after the predictions are fixed.
    check(read(dest/'receipt.json')['action']==digest(dest/'submitted.csv'),'submission has changed')
    for v in csv_in(raw/'source_files.csv'):
        check(v['sha256']==digest(raw/v['path']),'historical file mismatch')
    src=raw/'evaluation_only'
    key=csv_in(src/'steps.csv')
    hist=csv_in(src/'increments.csv')
    ref=csv_in(data/'ansys_check.csv')
    x=read(data/'models/G35/model.json')
    s=Structure(x)
    U=np.array([decode(raw/'observed'/f'u{i:02}.txt',s.n).ravel()[s.free] for i in range(1,15)])
    bars=np.array([decode(src/f'bar{i:02}.txt',len(s.c)) for i in range(1,15)])
    recovered=(s.B@U.T).T*s.k
    for h,row in enumerate(key):
        if int(row['member'] or 0):
            recovered[h,int(row['member'])-1]*=1-float(row['d'])
    export_difference=float(np.max(abs(recovered-bars[:,:,0])))
    check(export_difference<1e-5,'exported full precision force and displacement incompatible')
    independent_count=int(np.sum(recovered.astype(np.float32).astype(np.float64)==bars[:,:,1]))
    check(independent_count==4704,'displacement-to-float check')
    rounded=bars[:,:,0].astype(np.float32).astype(np.float64)
    rounded_count=int(np.sum(rounded==bars[:,:,1]))
    external=[];comparisons=[]
    F=np.column_stack([s.F[z] for z in ['C06','WX']])
    nu,nf=s.response(F)
    for v,w in zip(csv_in(dest/'submitted.csv'),ref):
        j=int(v['k'])-1
        check(v['k']==w['k'] and abs(float(v['score'])-float(w['score']))<.0001,'published score')
        check(all(v[n]==w[n] for n in ('leader','alarm','issued','write')),'published decision mismatch')
        i=int(key[j]['member'] or 0);d=float(key[j]['d'])
        check(key[j]['member']==key[j+1]['member'] and key[j]['d']==key[j+1]['d'] and
              key[j]['load']=='C06' and key[j+1]['load']=='W+X','bad state or load mapping')
        check(digest(dest/f'step_{j+1:02d}/prediction.json')==v['prediction_sha256'],'prediction updated')
        external.append(dict(step=j+1,member1=i,d=d,lead_hit=int(i==int(v['leader'])),
            alarm=v['alarm'],effective=int(str(i) in v['issued'].split()),abs_score_diff=abs(float(v['score'])-float(w['score']))))
        if not i:continue
        pu,pf=s.response(F,i,d)
        for l in range(2):
            cur=j+l
            rec=dict(step=cur+1,member1=i,d=d,load=key[cur]['load'])
            for k,y,z,e in [('u_m',U[cur]-U[l],pu[:,l]-nu[:,l],1e-11),
                   ('N_rec_N',bars[cur,:,0]-bars[l,:,0],pf[:,l]-nf[:,l],1e-5),
                   ('N_raw_N',bars[cur,:,1]-bars[l,:,1],pf[:,l]-nf[:,l],1e-5)]:
                err=float(np.linalg.norm(y-z));limit=1e-6*np.linalg.norm(z)+e
                rec.update({k+'_error':err,k+'_limit':limit,k+'_pass':int(err<=limit)})
                check(rec[k+'_pass']==int(hist[cur-2][k+'_pass']),'published tolerance decision')
            diff=(bars[cur,:,1]-bars[l,:,1])-(rounded[cur]-rounded[l])
            rec.update(rounding_residual_N=float(np.max(abs(diff))))
            comparisons.append(rec)
    write(external,dest/'evaluation.csv');write(comparisons,dest/'increments.csv')
    stat=dict(steps=len(U),damage_states=len(external)-1,pre_hits=sum(v['lead_hit'] for v in external),
        R3_count=sum(v['effective'] for v in external),max_abs_score_diff=max(t['abs_score_diff'] for t in external),
        from_U_max_error_N=export_difference,from_U_matches_float32=independent_count,
        matches_float32=rounded_count,values=rounded.size,**{k:sum(q[k] for q in comparisons) for k in ('u_m_pass','N_rec_N_pass','N_raw_N_pass')},
        maximum_rounding_residual_N=max(w['rounding_residual_N'] for w in comparisons))
    check([stat[k] for k in ('steps','damage_states','pre_hits','R3_count','matches_float32','values','u_m_pass','N_rec_N_pass','N_raw_N_pass')]==[14,6,6,5,4704,4704,12,12,0],'software check changed')
    save(dest/'summary.json',stat)
    print(json.dumps(stat,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('submit','grade','both'))
    p.add_argument('--dest',type=Path,required=True)
    a=p.parse_args()
    if a.step in ('submit','both'):
        a.dest.mkdir(parents=True,exist_ok=False)
        submit(a.dest)
    if a.step in ('grade','both'):grade(a.dest)

