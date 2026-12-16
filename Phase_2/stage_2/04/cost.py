from tables import *
def cost():
    data=rows(O/"speed/summary.csv")
    for r in data:
        r["scale"]=r["tag"].split("_")[2]
        r["license_ms"]=0
        r["clock"]="resident + separate input IO estimate"
        rt=load("speed/runs/"+r["method"]+"/runtime.json")
        r.update({"startup_"+k:v for k,v in rt.items() if k.endswith("_s")})
    jobs=rows(O/"mapdl/jobs.csv");ch=rows(O/"mapdl/channels.csv")
    for x in rows(O/"mapdl/means.csv"):
        z=[i for i in jobs if i["tag"]==x["tag"] and i["n"]==x["n"]]
        y=[i for i in ch if i["tag"]==x["tag"] and i["n"]==x["n"] and i["check"]=="cross"]
        v=[float(i["total_s"])*1000 for i in z]
        need(len(v)==3 and len(y)==int(x["n"])*9,"MAPDL")
        data.append(dict(tag=x["tag"],scale=x["scale"],n=x["n"],method="MAPDL",cached="False",reps=len(z),total_rhs=len(y)//3,
              clock="independent end-to-end cold incl input IO",including_io_ms=mean(v),median_ms=np.median(v),p95_ms=np.quantile(v,.95),
              first_ms=v[0],sum_forward_s=sum(v)/1000,io_ms=1000*float(x["read_s"]),transfer_ms=0,
              process_peak_tree_MiB=max(float(i["peak_tree_MiB"]) for i in z),E=x["mean_E_FE"],failed_rhs=0,
              **{q+"_rel":avg([i for i in y if i["channel"]==q],"rel_FE") for q in Q},
              **{k[:-2]+"_ms":float(x[k])*1000 for k in ("convert_s","deck_s","process_s","license_s","prep7_s","solution_pre_s","compute_s","solution_post_s","post1_s","receipt_s")}))
    need(len(data)==88 and all(i["tag"] in L["timing"]["tags"] for i in data),"matrix")
    savecsv("tables/3-1.csv",sorted(data,key=lambda i:(i["scale"],int(i["n"]),i["cached"],i["method"])))
    summary=[]
    for (m,),v in group(data,"method").items():
        summary.append(dict(method=m,reps=sum(int(i["reps"]) for i in v),rhs=sum(int(i["total_rhs"]) for i in v),
            failed=sum(int(i["failed_rhs"]) for i in v),sum_forward_s=sum(float(i["sum_forward_s"]) for i in v),
            sum_fb_s=sum(float(i["sum_fb_s"]) for i in v) if m!="MAPDL" else None,
            sum_first_s=sum(float(i["first_ms"]) for i in v)/1.e3 if m!="MAPDL" else None))
    savecsv("tables/cost_totals.csv",summary)
if __name__=="__main__":cost()
