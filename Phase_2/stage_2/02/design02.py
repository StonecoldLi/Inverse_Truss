"""Freeze reserves before main sampling. No FE output is an input to a draw."""
from batch02 import *
FAMILIES=("F1","C1","C2")
GRIDS=[[(7,6),(8,6),(9,6),(8,7),(10,6)],[(10,8),(11,8),(11,9),(12,9),(12,10)],
       [(14,11),(15,12),(16,12),(16,14),(17,13)],[(19,15),(20,16),(21,15),(22,16),(21,17)],
       [(23,17),(24,18),(25,19),(24,20),(26,19)]]
CROSS=[("C1",5),("F1",1),("C1",1),("C1",2),("C2",2),("C2",3),("F1",3),("F1",4),("C1",4),("C2",5)]
QUOTA={"train":[[15,15,14,0,0],[15,14,14,0,0],[14,14,15,0,0]],
       "dev":[[2]*5]*3,"test":[[2,3,3,3,3],[3,2,2,3,3],[2,2,3,3,3]],"reserve":[[2]*5]*3}
RULES=dict(geometry_seed=2401,group_seed=2402,engine="PCG64 SHA256(JSON key) LE u32",
 streams=["train","dev","test","reserve","condition","damage","derivative","retry","spectrum"],
 quota=QUOTA,grid_choices=GRIDS,spacing_m=[2.6,3.2],ratios={"F1":[.058,.077,0,0],
 "C1":[.032,.043,.153,.192],"C2":[.021,.028,.120,.161]},max_attempts=20,
 mechanism=["M","A","G"],damage_edges=[.05,.23,.415,.60],paired_cases=["C06","W+X"],
 roles=["upper_chord","lower_chord","web"],region="3 members incident at upper interior, M/G d=0.25, C06/W+X",
 conditional="9 of nested 25: one new spatial load, add one interior upper Z restraint under C06; curved rise factors 0.95,1.05 with follower and fixed F",
 novel="independent interior upper point force -1000 N in Z, deterministic spatial stream, both residuals >=0.30",
 near_load_relative=1.e-8,basis=B,coefficients=combos(),cross_cells=CROSS,
 modal="first C1 S5 dev, first selected web, H/M/A/G; first 8 extend through cluster plus one",
 phase3=dict(source="phase3_independent_design_pool",stream=[2401,"reserve"],templates="all 15 cells, same grid bounds",
   load_A="C06",load_B="independent interior upper point in Z from reserve stream, require dual residual >=.30 before future use",
   exclusion="exclude every connected project/design/near-duplicate component, no responses in Batch1a"))
def schedule(role):
    items=[]
    for family,counts in zip(FAMILIES,QUOTA[role]):
        for k,count in enumerate(counts,1):
            stream=rng(2402,role,family,k,"grid")
            order=stream.permutation(5)
            for j in range(count):
                m,n=GRIDS[k-1][order[j%5]]
                tag=f"{role}_{family}_S{k}_{j+1:02d}"
                items.append(dict(seat_id=tag,role=role,family=family,scale=f"S{k}",m=m,n=n,
                    purpose="phase3_only" if role=="reserve" else "formal_batch1a",support_prototype=family,
                    h_reference="D" if family=="C2" else "B",f_reference={"F1":None,"C1":"B","C2":"D"}[family],
                    synthetic_boundary=False))
    return items
def candidate(item,k):
    tag=item["seat_id"]
    keys=[2401,item["role"],tag,"draw" if k==1 else "retry",k]
    u,v,w=map(float,rng(*keys).random(3))
    a,b,c,d=RULES["ratios"][item["family"]]
    return dict(item,a_m=2.6+.6*u,h_ratio=a+v*(b-a),f_ratio=c+w*(d-c),attempt=k,rng_key=keys)
def roster(items):
    groups=defaultdict(list)
    for x in items: groups[x["role"],x["family"],x["scale"]].append(x["seat_id"])
    for key,ids in groups.items(): rng(2402,*key,"assign").shuffle(ids)
    train=[v for k,v in groups.items() if k[0]=="train"]
    ranks=[]
    for j in range(max(map(len,train))):
        ids=[v[j] for v in train if j<len(v)]
        rng(2402,"nested",j).shuffle(ids)
        ranks+=ids
    need(len(ranks)==130,"rank_count")
    control=[v[0] for v in train]
    region=[v[0] for k,v in groups.items() if k[0] in ("dev","test")]
    apdl=[groups["dev",f,f"S{k}"][0] for f,k in CROSS]
    return dict(train_order=ranks,conditional=control,region=region,apdl=apdl,modal=apdl[0],
       extrapolation=[i["seat_id"] for i in items if i["role"]=="dev" and i["scale"] in ("S4","S5")],
       nested={str(k):ranks[:k] for k in (25,50,100,130)})
def draws(s,record,selected):
    tag=s["seat_id"]
    bars=record["l1"]["members"]
    order=rng(2402,s["role"],tag,"damage","strata").permutation(3)
    chosen=[]
    for role,j in zip(RULES["roles"],order):
        stream=rng(2402,s["role"],tag,"damage",role)
        members=[e for e in bars if e["role"]==role]
        bar=members[stream.integers(len(members))]
        bounds=RULES["damage_edges"]
        chosen.append(dict(role=role,member_id=bar["id"],ends=bar["ends"],d=stream.uniform(bounds[j],bounds[j+1]),stratum=int(j)+1))
    region=[]
    interior=[n["id"] for n in record["node_grid"] if n["layer"]=="upper" and
                 0<n["i"]<s["m"] and 0<n["j"]<s["n"]]
    if tag in selected["region"]:
        gen=rng(2402,tag,"region")
        center=interior[gen.integers(len(interior))]
        region=gen.choice([b["id"] for b in bars if center in b["ends"]],3,replace=False).tolist()
    nodes=rng(2402,tag,"condition").permutation(interior).tolist()
    return dict(single=chosen,region=region,conditional=tag in selected["conditional"],
        support_node=nodes[0] if tag in selected["conditional"] else None,
        independent_node=nodes[1] if tag in selected["conditional"] or s["role"]=="test" else None,
        table_D=s["role"]=="test",apdl=selected["apdl"].index(tag)+1 if tag in selected["apdl"] else 0)
def freeze():
    lock("rules.json",RULES)
    lock("phase3_seats.json",schedule("reserve"))
    seats=sum((schedule(r) for r in ("dev","train","test")),[])
    lock("seats.json",seats)
    lock("roster.json",roster(seats))
    table("coefficients.csv",[dict(case=k,group="original" if int(k[1:])<=24 else "interpolation",
                              **dict(zip(B,v))) for k,v in combos().items()])
if __name__=="__main__": freeze()
