"""No MAPDL call. Check repeat identities and C06 consistency from the text receipts."""
from cold import HERE, JOBS, TAGS, read, csvrows, need, np, sha, table, save, apdl
import re

def check():
    plan=read(HERE/"plan.json");jobs=csvrows(HERE/"jobs.csv")
    need(len(jobs)==24 and [j["run"] for j in jobs]==[j["run"] for j in plan["jobs"]],"roster")
    need(sha(HERE/"cold.py")==plan["code_sha"] and sha(HERE.parent/"lock.json")==plan["lock_sha"],"plan")
    stamps=[];out=[];summaries=[]
    for t in TAGS:
        for n in (1,30):
            group=[j for j in jobs if j["tag"]==t and int(j["n"])==n]
            need(len(group)==3 and {int(r["rep"]) for r in group}=={1,2,3},"repeats")
            need(len({j["deck_sha256"] for j in group})==1,"deck changed")
            payloads=[];installed=[]
            for j in group:
                folder=JOBS/j["run"];launch=read(folder/"launch.json")
                pid,=re.findall(r"Process ID:\s*(\d+)",(folder/"solve.out").read_text(encoding="ascii",errors="replace"))
                stamps.append((pid,launch["timestamp"]))
                payloads.append({f.name:sha(f) for f in folder.glob("*.txt")})
                installed.append(read(folder/"audit.json")["active"])
            need(all(u==installed[0] for u in installed),"active model")
            summaries.append(dict(tag=t,loads=n,starts=len(group),same_deck=True,same_active=True,
                                 same_text=all(u==payloads[0] for u in payloads),files=len(payloads[0])))
        for rep in (1,2,3):
            c={};idx={}
            for n in (1,30):
                folder=JOBS/next(j["run"] for j in jobs if j["tag"]==t and int(j["rep"])==rep and int(j["n"])==n)
                item,=[d for d in read(folder/"expected_apdl.json")["static"] if d["case"]=="C06"]
                idx[n]=item["tag"]
                c[n]={k:np.loadtxt(folder/(k+item["tag"]+".txt"),ndmin=2) for k in ("force","u","bar","rf")}
            for key,cols in (("force",[1,2,3]),("u",[1,2,3]),("bar",[1]),("bar",[2]),("rf",[2])):
                id_cols=2 if key=="rf" else 1
                need(np.array_equal(c[1][key][:,:id_cols],c[30][key][:,:id_cols]),"id order")
                v,w=(c[n][key][:,cols] for n in (1,30))
                floor=1e-12 if key=="u" else (1.e-6 if key=="bar" else 1.)
                error=apdl._rel(v,w,floor)
                cut=1.e-6 if key=="bar" and cols==[2] else 1.e-10
                out.append(dict(tag=t,rep=rep,case="C06",slot_1=idx[1],slot_30=idx[30],
                               channel="native_N" if key=="bar" and cols==[2] else {"force":"F","u":"u","bar":"N","rf":"R"}[key],
                               norm_1=np.linalg.norm(v),norm_30=np.linalg.norm(w),rel=error,limit=cut,passed=error<=cut))
    need(len(set(stamps))==24,"process stamps")
    table(HERE/"repeat_check.csv",summaries);table(HERE/"C06_pair_check.csv",out)
    result=dict(unique_launches=len(set(stamps)),same_raw_group_count=sum(r["same_text"] for r in summaries),
                groups=len(summaries),C06_checks=len(out),passed=sum(r["passed"] for r in out),
                max_rel={q:max(r["rel"] for r in out if r["channel"]==q) for q in ("u","N","R","native_N","F")})
    save(HERE/"pair_checks.json",result)
    print(result)
    need(result["passed"]==60,"paired C06")
if __name__=="__main__":check()
