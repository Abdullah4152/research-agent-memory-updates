"""Re-ask every failed/unparseable probe once, from the stored memory, with a larger completion budget (24k vs 6k).
Uniform rule: any model, any design, any probe whose stored output is empty or has no JSON object. raw/ is never modified."""
import sys,os,json,urllib.request,concurrent.futures as cf
import run
from run import *
model,keyf=sys.argv[1],sys.argv[2]
_o=urllib.request.urlopen
run.urllib.request.urlopen=lambda r,timeout=None:_o(r,timeout=900)
W={w["id"]:w for w in json.load(open("data/worlds.json"))}
os.makedirs("patched",exist_ok=True)
f=model.replace("/","_")+".jsonl";out="patched/"+f
done={(x["key"],x["probe"]) for x in map(json.loads,open(out,encoding="utf-8"))} if os.path.exists(out) else set()
cl=Client(model,[l.strip() for l in open(keyf) if l.strip()])
T=[]
for l in open("raw/"+f,encoding="utf-8"):
    r=json.loads(l)
    bad=[("state",t) for t,s in r["states"].items() if s is None]+[(k,"20") for k in("recall","cf") if js(r[k]) is None]
    for k,t in bad:
        p=k+":"+t
        if (r["key"],p) not in done:T.append((r,k,int(t),p))
print(model,"to patch",len(T),flush=True)
def one(a):
    r,k,t,p=a;w=W[r["world"]];q={"state":q_state,"recall":q_recall,"cf":q_cf}[k](w)
    mem=r["mems"][t-1] if r["mems"] else ""
    try:o=cl.chat("\n\n".join([POLICY,header(w),ctx(r["design"],w,t,mem,q),"TASK:\n"+q]),24000,3)
    except Infra as e:print("INFRA",r["key"],p,e,flush=True);return
    with LOCK:open(out,"a",encoding="utf-8").write(json.dumps(dict(key=r["key"],probe=p,raw=o))+"\n")
with cf.ThreadPoolExecutor(8) as ex:list(ex.map(one,T))
print(model,"patched",flush=True)
