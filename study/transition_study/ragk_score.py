"""Score BM25 top-K retrieval (ragk/<K>/) next to the main top-3 arm (perprobe/). -> results/ragk.json (only if all three models complete)"""
import json, os
import numpy as np

W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
M = {"Super": "nvidia_nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia_nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai_minimax-m3.1-flash"}


def score(P):
    ch, sm, und, wr, cur = [], [], [], [], []
    for k, x in P.items():
        wid, d, i, kind = k.split("|")
        c = W[wid]["cf"][int(i)]
        ok = x["a"] == x["gold"]
        if kind == "cur":
            cur.append(ok)
            continue
        (ch if c["before"] != c["after"] else sm).append(ok)
        und.append(x["a"] == "undetermined")
        wr.append(not ok and x["a"] != "undetermined")
    return dict(cur=100 * np.mean(cur), bal=50 * (np.mean(ch) + np.mean(sm)), chg=100 * np.mean(ch), same=100 * np.mean(sm),
                und=100 * np.mean(und), wrong=100 * np.mean(wr), n=len(und))


def load(path, design):
    P = {}
    for l in open(path, encoding="utf8"):
        x = json.loads(l)
        if x["k"].split("|")[1] == design:
            P.setdefault(x["k"], x)
    return P


out, complete = {}, True
for K in (10,):
    for nm, m in M.items():
        p = "ragk/%d/%s.jsonl" % (K, m)
        if not os.path.exists(p):
            complete = False
            continue
        P = load(p, "rag%d" % K)
        need = sum(len(w["cf"]) for w in W.values())
        ncf = sum(1 for k in P if k.endswith("|cf"))
        if ncf < need:
            complete = False
        s = score(P)
        s["complete"] = ncf >= need
        out["k%d|%s" % (K, nm)] = {a: (round(float(b), 1) if not isinstance(b, bool) else b) for a, b in s.items()}
        print("K=%d %-8s cf %d/%d  " % (K, nm, ncf, need) + " ".join("%s %.1f" % (a, b) for a, b in s.items() if a not in ("n", "complete")))
for nm, m in M.items():
    s = score(load("perprobe/%s.jsonl" % m, "rag"))
    out["k3|%s" % nm] = {a: round(float(b), 1) for a, b in s.items()}
    print("K=3  %-8s " % nm + " ".join("%s %.1f" % (a, b) for a, b in s.items() if a != "n"))
if complete:
    json.dump(out, open("results/ragk.json", "w"), indent=1)
    print("written results/ragk.json")
else:
    print("incomplete; not written")
