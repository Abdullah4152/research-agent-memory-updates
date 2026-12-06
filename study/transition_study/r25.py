import json, random, os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
import importlib.util
spec = importlib.util.spec_from_file_location("L", "lastexp_score.py"); L = importlib.util.module_from_spec(spec)
# avoid running module body: re-implement minimal pieces
exec(open("lastexp_score.py", encoding="utf8").read().split("\nout = {}\nrng")[0], L.__dict__)
MEM = ["full", "rag", "summary", "facts", "ledger", "letta", "notes"]
IDS = {"Super": "nvidia/nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia/nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai/minimax-m3.1-flash"}
def st(rs):
    ch=[r for r in rs if r["change"]]; sm=[r for r in rs if not r["change"]]
    f=lambda g: np.mean([1.0 if r["ok"] else (0.5 if r["abst"] else 0.0) for r in g])
    return dict(half=100*(f(ch)+f(sm))/2, chg=100*np.mean([r["ok"] for r in ch]),
                cur=100*np.mean([r["cur"] for r in rs]), bal=100*(np.mean([r["ok"] for r in ch])+np.mean([r["ok"] for r in sm]))/2)
rng=random.Random(5); B=2000
res={"half":dict(n=0,both=0,cur=0,prb=0,none=0,rev=0), "tost":[], "flip":[]}
inz=lambda c:c[0]<=0<=c[1]
for nm,m in IDS.items():
    R=L.load(L.HERE,m)
    comp=lambda d:{w for w,v in R[d].items() if len(v)==len(L.W[w]["cf"])}
    for i,a in enumerate(MEM):
        for b in MEM[i+1:]:
            ws=sorted(comp(a)&comp(b))
            d=lambda s,k: st([r for w in s for r in R[a][w]])[k]-st([r for w in s for r in R[b][w]])[k]
            BS=[rng.choices(ws,k=len(ws)) for _ in range(B)]
            v={k:[d(s,k) for s in BS] for k in ("cur","half","chg","bal")}
            ci=lambda k,lo=2.5,hi=97.5:[np.percentile(v[k],lo),np.percentile(v[k],hi)]
            c,p=not inz(ci("cur")),not inz(ci("half"))
            res["half"]["n"]+=1
            res["half"]["both" if c and p else "cur" if c else "prb" if p else "none"]+=1
            if c and p and (d(ws,"cur")>0)!=(d(ws,"half")>0): res["half"]["rev"]+=1
            if not c:
                c90=ci("cur",5,95)
                res["tost"].append((nm,a,b,round(d(ws,"cur"),1),[round(x,1) for x in c90], max(abs(c90[0]),abs(c90[1]))))
            # balance flips a decision: change-only vs balanced, both significant, opposite signs
            cc,cb=ci("chg"),ci("bal")
            if not inz(cc) and not inz(cb) and (d(ws,"chg")>0)!=(d(ws,"bal")>0):
                res["flip"].append((nm,a,b,round(d(ws,"chg"),1),[round(x) for x in cc],round(d(ws,"bal"),1),[round(x) for x in cb]))
h=res["half"]; h["dis"]=h["cur"]+h["prb"]+h["rev"]; print("HALF-CREDIT table", h)
T=res["tost"]; print("tied pairs", len(T))
for mg in (10,15,20): print(" equivalent within +-%d (90%% CI):"%mg, sum(1 for x in T if x[5]<mg))
print("FLIPS change-only vs balanced:", res["flip"])
json.dump(res, open("results/r25.json","w"), indent=1, default=float)
