import os
import json,re,collections,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
W={w["id"]:w for w in json.load(open("data/worlds.json"))}
out={}
for nm,m in [("Super","nvidia_nemotron-3.5-super-vl-120b-a12b"),("Ultra","nvidia_nemotron-3-ultra-550b-a55b"),("MiniMax","minimaxai_minimax-m3.1-flash")]:
    mem={}
    for l in open("factsrc/%s.mem.jsonl"%m,encoding="utf8"):
        x=json.loads(l); v=x["mem"]; mem[x["world"]]=v[-1] if isinstance(v,list) else v
    P={}
    for l in open("factsrc/%s.probes.jsonl"%m,encoding="utf8"):
        x=json.loads(l); P.setdefault(x["k"],x)
    s=collections.Counter()
    for k,x in P.items():
        wid,i,kind=k.split("|")
        if kind!="cf": continue
        c=W[wid]["cf"][int(i)]; src=re.findall(r"Source (\w+\d+)",c["text"])
        kept=bool(src) and src[0] in mem[wid]; ch=c["before"]!=c["after"]
        s["n"]+=1; s["kept"]+=kept
        tag=("kept" if kept else "drop")+("_ch" if ch else "")
        s[tag+"_n"]+=1; s[tag+"_wrong"]+= x["a"] not in (x["gold"],"undetermined"); s[tag+"_right"]+=x["a"]==x["gold"]; s[tag+"_und"]+=x["a"]=="undetermined"
        s["und"]+=x["a"]=="undetermined"
    out[nm]=dict(s)
    print(nm,"kept",s["kept"],"/",s["n"],"und",round(100*s["und"]/s["n"]),
      "| dropped&change wrong",round(100*s["drop_ch_wrong"]/max(1,s["drop_ch_n"])),"n",s["drop_ch_n"],
      "| kept&change wrong",round(100*s["kept_ch_wrong"]/max(1,s["kept_ch_n"])),"right",round(100*s["kept_ch_right"]/max(1,s["kept_ch_n"])))
json.dump(out,open("results/srcsplit.json","w"),indent=1)
