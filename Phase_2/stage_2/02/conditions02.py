"""Confirm that support/curvature variations introduce no new cross-component links."""
from batch02 import *
from admit02 import historical
from states02 import support_variant
from geometry02 import generate

def main():
    accepted=models()
    groups=read("closure.json.gz")
    base=groups["components"]
    objs=[shape(r,tag) for tag,r,_ in historical()]
    for tag in list(read("phase3_lock.json"))+list(accepted):objs.append(shape(geom(tag),tag))
    need(len(objs)==len(base)==275 and not groups["quarantined"],"base")
    known=[dedup.shape_index(g) for g in objs]
    extra=[]
    rows=[]
    for tag in read("roster.json")["conditional"]:
        s=accepted[tag]["seat"]
        r=geom(tag)
        h=fe.build(r,s)
        variants=read(f"audit/{tag}.json.gz")["variants"]
        for name,a in variants.items():
            if name=="support":
                other,_=support_variant(h,r,s,accepted[tag]["support_node"])
            else:
                other=generate(dict(s,f_ratio=s["f_ratio"]*(.95 if name=="rise095" else 1.05)))
            need(other["l1"]["geometry_id"]==a["geometry_id"],"geometry")
            variant_id=tag+"."+name
            obj=shape(other,variant_id)
            idx=dedup.shape_index(obj)
            block=[dedup.compare(o,obj,shapes=(prior,idx)) for o,prior in zip(objs,known)]
            own=[p for p in block if p["decision"]=="merge"]
            need(tag in {p["left_id"] for p in own} and all(p["left_id"].split(".")[0]==tag for p in own),
                 "condition_bridge:"+tag)
            extra.extend(block)
            objs.append(obj)
            known.append(idx)
            rows.append(dict(tag=tag,variant=name,variant_id=variant_id,geometry_id=a["geometry_id"],
              config=a["config"],frozen_parent=base[tag],bound_to=[p["left_id"] for p in own],pairs=len(block)))
    g,q=dedup.close_groups(objs,groups["pairs"]+extra)
    alias={g[k]:parent for k,parent in base.items()}
    need(len(rows)==21 and len(alias)==len(set(g.values()))==len(set(base.values()))==270 and not q
         and all(alias[g[k]]==p for k,p in base.items()) and
         all(alias[g[r["variant_id"]]]==r["frozen_parent"] for r in rows),"extended_closure")
    save("conditional_closure.json.gz",dict(components=g,aliases=alias,added_pairs=extra,quarantine=list(q)))
    table("conditional_closure.csv",rows)
    print("extended components",len(g),len(alias),"extra checks",len(extra))
if __name__=="__main__":main()
