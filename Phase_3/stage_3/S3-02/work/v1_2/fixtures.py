"""Deterministic regression fixtures only. No trial data, inference, fitting, or random draws."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from accounting import freeze, score, summary, cp_upper
from gate import inspect, assess, check_cut, check_published, precise_side, require, scorer

D=Path(__file__).resolve().parent
NEG=[]
Z=-math.inf


def reject(name, fn, *args, **kwargs):
    try:
        fn(*args,**kwargs)
    except ValueError as e:
        NEG.append(dict(case=name,reason=str(e)))
    else:
        raise ValueError('should reject '+name)


def single(s=2., j=1, M=5, submitted=None):
    # Known position, exactly one nonzero mass. Others cross the capacity together.
    weights=[Z]*M
    weights[j-1]=s
    row=dict(score=s if submitted is None else submitted,log_norm=s,pre=[j],point=.15,
             groups=[[j],[i for i in range(1,M+1) if i!=j]],leader=j)
    return inspect(row,weights,M)


def thresholds():
    above=math.nextafter(1.,math.inf)
    below=math.nextafter(1.,-math.inf)
    spoof=single(1.,M=4,submitted=1.+1e-10)
    # inspect already ran 1.1's guard. Exactly reproduce the earlier two mistakes.
    old=[scorer.release(spoof.compact(),t,1.) for t in (1.,0.)]
    require(all(x['alarm'] and x['write']==1 for x in old),'expected original crossing')
    results=[]
    def case(name,p,t,up,alarm,write,hold,confirmed=None):
        x=assess(p,t,up,confirmed=confirmed)
        require((x['alarm'],x['write'],x['hold'])==(alarm,write,hold),name)
        results.append(dict(case=name,submitted=p.submitted,recomputed=p.independent,
                            tau=t,update_tau=up,confirmed=confirmed,**x))
        return x
    case('equal',single(1.),1.,1.,False,None,None)
    case('below',single(below),1.,1.,False,None,None)
    case('above',single(above),1.,1.,True,1,None)
    case('equal_update',single(1.),0.,1.,True,None,None)
    case('false_positive_1e-10',spoof,1.,1.,None,None,'alarm')
    case('true_receipt_preserved',spoof,1.,1.,True,None,'alarm',True)
    case('false_negative_ulp',single(above,submitted=1.),1.,1.,None,None,'alarm')
    case('same_side',single(1.,submitted=1.+1e-10),.5,.75,True,1,None)
    u=case('update_only',spoof,0.,1.,True,None,'update')
    require(u['issued']==[1] and u['first']==1,'location lost for update only')
    case('update_reverse',single(above,submitted=1.),0.,1.,True,None,'update')
    case('retained_alarm',single(0.),1.,1.,True,None,'alarm',True)
    # Two finite terms with a ratio too small to resolve a comparison to a tiny positive cut.
    tiny=inspect(dict(score=1e-100,log_norm=0.,pre=[1,2],leader=1,point=.15,
                groups=[[1],[2],[3,4,5]]),[0.,-900.,Z,Z,Z],5)
    # At a tiny cut an unresolved path cannot be turned into credit.
    x=case('tiny_multi',tiny,1e-150,1e-150,None,None,'alarm')
    require(x['alarm_check']=='unresolved','precision hold')
    require(precise_side((0.,0.),.69) is True and precise_side((0.,0.),.70) is False,'two weights')
    chain=inspect(dict(score=math.log(3.)-.8e-12,log_norm=math.log(4.)-1.2e-12,
                       pre=[],groups=[[1,2,3,4]],leader=None,point=None),
                  [0.,-.8e-12,-1.6e-12,-2.4e-12],4)
    require(assess(chain,0.)['issued']==[] and assess(chain,0.)['alarm'],'transitive tie')
    ok=assess(single(),1.)
    for key,value in [('write',5),('d_hat',.2),('first',True),('issued',[1,2])]:
        reject('forged_'+key,check_published,ok,dict(ok,**{key:value}))
    reject('forged_group',inspect,dict(spoof.compact(),groups=[[1]],log_norm=1.),[1.,Z,Z,Z],4)
    reject('all_zero',inspect,dict(spoof.compact(),log_norm=1.),[Z]*4,4)
    reject('extra_score_gap',single,1.,1,5,1.+3e-10)
    reject('invalid_update',assess,single(),1.,.5)
    col=[single(float(i)) for i in range(25)]
    frozen=dict(rank=24,n=25,tau=23.,equal=1,above=1)
    check_cut(col,frozen)
    reject('tampered_cal_column',check_cut,col[:23]+[single(23.,submitted=23.+1e-10),col[24]],frozen)
    reject('tampered_cal_cut',check_cut,col,dict(frozen,tau=23.+1e-10))
    reject('tampered_cal_rank',check_cut,col,dict(frozen,rank=23))
    reject('incomplete_cal',check_cut,col[:-1],frozen)
    return dict(old_release=old,tests=results)


def fixture():
    roster,attempts,receipts=[],[],[]
    def add(k,p,status='ok',stage='post',confirmed=None,known=True,M=5):
        roster.append(dict(token=k,M=M,g='fixture'))
        if p is not None:
            attempts.append(dict(token=k,packet=p))
        if status is not None:
            receipts.append(dict(token=k,status=status,stage=stage,confirmed=confirmed,
                              reason='' if status=='ok' else status,receipt='synthetic/'+k,
                              allow_write=True,write_known=known,budget_used=2))
    add('h_write',single(j=5))
    add('h_pre',single(),'over_budget','pre',False)
    add('h_post',None,'failed','post',False)
    add('h_reported',None,'failed','during',True)
    add('h_missing',None,None)
    add('lost_rank',None,'failed','post',True)
    add('lost_alarm',single(),'over_budget','during',False)
    add('lost_both',None,'failed',None,None)
    add('post_no',None,'over_budget','post',False)
    add('known_empty',inspect(dict(score=math.log(3.),log_norm=math.log(4.),pre=[],
            groups=[[1,2,3,4],[5]],leader=None,point=None),[0.,0.,0.,0.,Z],5))
    add('low_hit',single(0.))
    add('low_miss',single(0.,2))
    add('unknown_miss',single(j=2),'failed','pre',False)
    add('reported_early',single(),'over_budget','pre',True)
    add('loc_refusal',single(),'loc_R')
    add('mech_refusal',single(),'mech_R')
    add('no_update',single(),'no_update')
    add('missing',None,None)
    add('unverified_write',single(),known=False)
    add('last_true',single())
    add('last_wrong',single(j=5))
    add('last_right',single(j=5))
    add('last_abstain',single(j=5),'no_update')
    add('seven',single(j=7,M=7),M=7)
    return roster,attempts,receipts


def main(build):
    threshold=thresholds()
    R,A,F=fixture()
    blob,h=freeze('S3-02/synthetic/v1_2',R,A,F,1.)
    # Freeze normalized actions before attaching the deterministic answer table.
    def save(name,data):
        raw=(json.dumps(data,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
        path=D/name
        if build:
            with path.open('xb') as f:
                f.write(raw)
        require(raw==path.read_bytes(),name+' changed')
    save('fixture_frozen.json',dict(commitment=h,decisions=blob))
    answers=[]
    for r in R:
        k=r['token']
        y=0 if k.startswith('h_') else (5 if k in ('last_true','last_right','last_abstain') else 1)
        answers.append(dict(token=k,member=y,d=.20 if y else 0.))
    rows=score(blob,h,answers)
    d={x['token']:x for x in rows}
    s=summary(rows)
    require((s['healthy'],s['f'],s['u'],s['alpha_bounds'])==(5,2,2,[.4,.8]),'worst health')
    require((s['failed'],s['over_budget'],s['missing'])==(5,4,2),'failure counts')
    require((s['damage'],s['hits'],s['R1'],s['uncertain_hit'])==(19,5,5,1),'damage counts')
    require(s['R3_bounds']==[5/19,6/19] and s['damage_L1'] is None and s['healthy_L1'] is None,
            'unknown writes or selection')
    require(s['conditional_mae'] is None and s['writes']==dict(right=1,wrong=3,none=13,unknown=2),
            'write accounting')
    require(sum(s['AP'].values())==19 and all(s['AP'].values()),'AP coverage')
    for k,ap in [('lost_rank','1?'),('lost_alarm','?1'),('lost_both','??'),('post_no','0?'),
                 ('known_empty','10'),('low_hit','01'),('low_miss','00'),('unknown_miss','?0'),
                 ('reported_early','11')]:
        require(d[k]['AP']==ap,k)
    require(d['lost_rank']['pre'] is None and d['known_empty']['pre']==[],'null vs empty')
    for k,hit in [('loc_refusal',0),('mech_refusal',1),('no_update',1),('reported_early',0)]:
        require(d[k]['alarm'] and d[k]['R3']==hit and not d[k]['write'],k)
    for k,value in [('last_true',.35),('last_wrong',.35),('last_right',.05),
                    ('last_abstain',.20),('h_write',.15),('seven',.35)]:
        require(abs(d[k]['L1']-value)<1e-15,k)
    require(summary([d['last_right']])['alpha_bounds'] is None and
            summary([d['h_pre']])['R3_bounds'] is None,'absent denominator')
    require(cp_upper(0,0,0) is None and cp_upper(1,2,3)==1.,'CP edge')
    upper=cp_upper(s['f'],s['u'],s['healthy'])
    require(abs(upper-(1-.05/48)**.2)<1e-14 and upper>cp_upper(2,0,5),'CP worst case')
    reject('duplicate_roster',freeze,'x',R+R[:1],A,F,1.)
    reject('duplicate_attempt',freeze,'x',R,A+A[:1],F,1.)
    reject('duplicate_receipt',freeze,'x',R,A,F+F[:1],1.)
    reject('foreign_key',freeze,'x',R,A+[dict(A[0],token='alien')],F,1.)
    reject('wrong_M',freeze,'x',[dict(R[0],M=4)]+R[1:],A,F,1.)
    reject('missing_truth',score,blob,h,answers[:-1])
    reject('foreign_truth',score,blob,h,[dict(answers[0],member=6)]+answers[1:])
    fake=copy.deepcopy(blob)
    fake['rows'][0]['write']=1
    reject('post_freeze_edit',score,fake,h,answers)
    log=[dict(config=blob['config'],token=x['token'],g=x['g'],stage=x['stage'],
              status=x['status'],reason=x['reason'],alarm=x['alarm'],budget_used=x['budget_used'],
              missing=x['missing'],receipt=x['receipt'],L1=x['L1'],version='1.2')
         for x in rows if x['status']!='ok' or x['hold']]
    save('fixtures.json',dict(purpose='synthetic logic checks only',threshold=threshold,
         frozen=h,answers=answers,scored=rows,summary=s,events=log,
         cp_unit_test_upper=round(upper,12),negative_tests=NEG))
    print('PASS',len(threshold['tests']),'line tests,',len(rows),'synthetic states,',
          len(NEG),'rejections, all 9 A x P cells')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    main(parser.parse_args().build)
