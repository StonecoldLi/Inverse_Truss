"""Offline, known-specimen feasibility only. No truth/candidate inputs. Pure standard library."""
import csv,math,json,sys
from pathlib import Path
from statistics import NormalDist

class Rejected(Exception):
    pass
def need(value,reason):
    if not value:raise Rejected(reason)
def number(v):
    need(type(v) in (int,float) and math.isfinite(v),'nonfinite_or_wrong_type')
    return v
def ref_id(x):return isinstance(x,str) and bool(x.strip())
def compatible(boxes,channel,contrast,y,pad,py):
    return sorted({r['kind'] for r in boxes if float(r[channel+'lo'])-pad<=contrast<=float(r[channel+'hi'])+pad
                   and max(0,float(r['Ylo'])-py)<=y<=float(r['Yhi'])+py})
def check(packet,folder):
    meta={'purpose','specimen','member','end_nodes','gauge_m','azimuth_deg','method','reference',
          'cycles','round_corr_upper','noise','assurance','frames','position','geometry_frame'}
    need(isinstance(packet,dict) and set(packet)==meta,'unexpected_or_missing_fields')
    p=packet
    need(p['purpose']=='synthetic_check' and ref_id(p['specimen']),'research_only')
    def loadtable(name):
        with (folder/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    m=p['member']
    need(type(m)==int,'unknown_member')
    e=next((r for r in loadtable('split.csv')if int(r['member'])==m),None)
    need(e is not None,'unknown_member')
    need(p['end_nodes']==[int(e['node1']),int(e['node2'])],'physical_ends')
    need(len(p['gauge_m'])==2 and all(abs(number(v)-float(e[k]))<=1e-8 for k,v in zip(('gauge_start_m','gauge_end_m'),p['gauge_m'])),'physical_segment')
    t=p['azimuth_deg']
    need(len(t)==2 and abs((number(t[1])-number(t[0]))%180-90)<=1e-7,'diameters')
    n=p['cycles'];ref=p['reference'];s=p['method']
    need(type(n)==int and n>=1 and ref in ('shared','fresh') and s in ('V','F'),'design')
    rho=number(p['round_corr_upper']);scale=number(p['noise'])
    need(0<=rho<=1 and scale in (1,2),'covariance')
    a=p['assurance']
    need(set(a)=={'force_source','force_bound_N','model_record','drift_record','unload_record','covariance_record','calibration','load_record'},'evidence_keys')
    need(all(ref_id(v)for k,v in a.items() if k not in ('force_source','force_bound_N')),'missing_review')
    if s=='F':
        need(a['force_source']=='independent_sensor_simulation' and 0<=number(a['force_bound_N'])<=50,'independent_force_required')
    else:need(a['force_source']=='unused' and a['force_bound_N'] is None,'unexpected_force')
    frames=p['frames']
    need(isinstance(frames,list) and len(frames)==n*(3 if ref=='shared' else 4),'frame_count')
    idx={};byload={}
    for v in frames:
        need(set(v)=={'id','cycle','load','baseline','readings','qc'},'frame_fields')
        k=v['id'];i=v['cycle'];ld=v['load']
        need(v['qc']=='ok','bad_qc')
        need(ref_id(k) and k not in idx,'frame_id')
        need(type(i)==int and 1<=i<=n and ld in ('zero','C06','WX'),'unexpected_load')
        if ld=='zero':need(v['baseline'] is None,'baseline_cycle')
        else:
            need((i,ld) not in byload,'repeated_load')
            byload[i,ld]=k
        need(type(v['readings'])==list and len(v['readings'])==5,'channel_count')
        for x in v['readings']:number(x)
        idx[k]=v
    boxes=[r for r in loadtable('support.csv') if int(r['member'])==m and r['second']=='WX']
    need(len(boxes)==18,'table')
    c=float(boxes[0]['coef']);u=float(boxes[0]['ue_per_N'])
    # Gross unit/zero checks on the synthetic, pre-tared input. No field acceptance guarantee.
    for v in idx.values():
        x=v['readings']
        need(max(map(abs,x[:4]))<=2500,'strain_range')
        if v['load']=='zero':
            need(abs(x[4])<=(50 if s=='F' else 1),'zero_channel')
        elif s=='F':
            tag='C06' if v['load']=='C06' else 'other'
            need(any(float(q[tag+'_Nlo'])-50<=x[4]<=float(q[tag+'_Nhi'])+50 for q in boxes),'force_outside')
    used=set();values=[]
    for i in range(1,n+1):
        out=[];ids=[]
        for ld in ('C06','WX'):
            need((i,ld) in byload,'missing_load')
            v=idx[byload[i,ld]];j=v['baseline']
            need(ref_id(j) and j in idx and idx[j]['load']=='zero' and idx[j]['cycle']==i,'baseline_id')
            x=v['readings'];b=idx[j]['readings'];ids.append(j)
            if s=='V':
                tag='C06' if ld=='C06' else 'other'
                need(any(float(q[tag+'_dxlo'])-1<=x[4]-b[4]<=float(q[tag+'_dxhi'])+1 for q in boxes),'end_range')
            mean=math.fsum(f-g for f,g in zip(x[:4],b[:4]))/4
            # F uses a calibrated loaded axial reading. Its specified bound includes the zero check.
            out.append(mean+(c*(x[4]-b[4]) if s=='V' else -u*x[4]))
        need((ids[0]==ids[1])==(ref=='shared'),'baseline_reuse')
        used.update(ids);values.append(out[1]-out[0])
    need(len(used)==len(idx)-2*n,'unused_zero')
    need(p['geometry_frame']==byload[1,'C06'] and len(p['position'])==2,'chord_reference')
    y=math.hypot(*[number(x)for x in p['position']]);v=math.fsum(values)/n
    z=NormalDist().inv_cdf(.995)
    py=z*math.sqrt(2)*.05*scale
    single=scale*math.hypot(2.5*math.sqrt(1.3),.02*c if s=='V' else 0.)
    sd=single*(math.sqrt(2) if ref=='shared' else 2)
    pad=1+(.002*c if s=='V' else 100*u)+z*sd*math.sqrt(rho+(1-rho)/n)
    supported=compatible(boxes,s,v,y,pad,py)
    def sep(k,w,key):
        a0=[r for r in boxes if not float(r[key])]
        a1=[r for r in boxes if float(r[key])]
        return max(min(float(r[k+'lo'])for r in h)-max(float(r[k+'hi'])for r in g) for g,h in [(a0,a1),(a1,a0)])-2*w
    gv=sep(s,pad,'d');gy=sep('Y',py,'r')
    reason='outside' if not supported else 'overlap' if len(supported)>1 else 'inadequate_budget' if min(gv,gy)<=0 else 'conditional'
    return dict(status=reason,mechanism=supported[0] if reason=='conditional' else None,
        statistic_ue=v,position_mm=y,net_gap_ue=gv,net_gap_mm=gy,cost=5*len(frames)+2,
        possible=supported,scope='synthetic_known_member')
def inspect_packet(p,folder):
    try:return check(p,folder)
    except Rejected as e:return dict(status=str(e),mechanism=None)
    except (TypeError,KeyError,ValueError,OverflowError):return dict(status='malformed',mechanism=None)
if __name__=='__main__' and 'mode' not in globals():
    if len(sys.argv)!=2:raise SystemExit('reader.py example_V.json')
    def unique(fields):
        need(len(dict(fields))==len(fields),'duplicate_key')
        return dict(fields)
    try:
        d=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig'),object_pairs_hook=unique)
        print(json.dumps(inspect_packet(d,Path(__file__).resolve().parent),allow_nan=False,indent=2))
    except (ValueError,Rejected,OSError):print('{"status":"unreadable_or_duplicate","mechanism":null}')
