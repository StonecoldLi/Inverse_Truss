"""Aggregates from locked evaluation records only."""
def main():
    report=module("report",W/"report.py")
    data=rows(W/"scored.csv")
    for r in data:
        for k in ["g","j","rep","design"]+report._COUNTS:r[k]=int(r[k])
        for k in ["d","min_kN",*report._NUM]:
            if r[k]!="":r[k]=float(r[k])
    def export(name,a):
        print(name,len(a),flush=True)
        table(W/name,a)
    report.summarize(data,export)
    costs=defaultdict(list)
    for v in rows(W/"online.csv"):costs[v["method"],v["scenario"]].append(v)
    out=[]
    for (m,s),a in costs.items():
        ms=[float(r["ms"]) for r in a]
        out.append(dict(method=m,scenario=s,n=len(a),median_ms=np.median(ms),p95_ms=np.quantile(ms,.95),
                       total_s=sum(ms)/1000,candidates=sum(int(r["fits"]) for r in a)))
    table(W/"cost.csv",out)
    ncheck=defaultdict(list)
    for r in rows(W/"null_check.csv"):ncheck[r["method"]].append(r)
    out=[]
    for m,a in ncheck.items():
        rates=[float(r["rate"]) for r in a]
        out.append(dict(method=m,graphs=len(a),n=sum(int(r["n"]) for r in a),
                   alarms=sum(int(r["alarms"]) for r in a),mean=float(np.mean(rates)),minimum=min(rates),maximum=max(rates),
                   se=np.sqrt(sum(float(r["se"])**2 for r in a))/len(a)))
    table(W/"null_summary.csv",out)
