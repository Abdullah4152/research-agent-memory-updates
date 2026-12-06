"""Score the writer x reader fact-list grid: diagonal cells from perprobe/ (each model reads its own list), off-diagonal from crossread/.
Balanced accuracy strict (undetermined wrong) and NC (undetermined = no change), current status, and the undetermined share. -> results/cross.json"""
import json, os, collections
import numpy as np

W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
M = {"Super": "nvidia_nemotron-3.5-super-vl-120b-a12b", "MiniMax": "minimaxai_minimax-m3.1-flash"}
D = os.environ.get("DES", "facts")


def load(path):
    A = {}
    for l in open(path, encoding="utf-8"):
        x = json.loads(l)
        w, d = x["k"].split("|")[:2]
        if d == D:
            A.setdefault((w, x["k"].split("|")[2], x["k"].split("|")[3]), x)
    return A


def stats(A):
    cur = {}
    for (w, i, kind), x in A.items():
        if kind == "cur":
            cur[(w, x["q"])] = x["a"] == x["gold"]
    ch, sm, chn, smn, und, cu = [], [], [], [], [], []
    for (w, i, kind), x in A.items():
        if kind != "cf":
            continue
        c = W[w]["cf"][int(i)]
        ok = x["a"] == x["gold"]
        okn = ok or (x["a"] == "undetermined" and c["before"] == c["after"])
        (ch if c["before"] != c["after"] else sm).append(ok)
        (chn if c["before"] != c["after"] else smn).append(okn)
        und.append(x["a"] == "undetermined")
    cu = list(cur.values())
    return dict(bal=50 * (np.mean(ch) + np.mean(sm)), bal_nc=50 * (np.mean(chn) + np.mean(smn)), und=100 * np.mean(und),
                cur=100 * np.mean(cu), n=len(und), ncur=len(cu))


out = {}
for r, rm in M.items():
    for wr, wm in M.items():
        p = "perprobe/%s.jsonl" % rm if r == wr else "crossread/%s__%s.jsonl" % (rm, wm)
        if os.path.exists(p):
            s = stats(load(p))
            out["%s reads %s" % (r, wr)] = {k: round(float(v), 1) for k, v in s.items()}
            print("%-8s reads %-8s list: bal %5.1f  NC %5.1f  und %5.1f  cur %5.1f  (n=%d, cur n=%d)" % (r, wr, s["bal"], s["bal_nc"], s["und"], s["cur"], s["n"], s["ncur"]))
json.dump(out, open("results/cross_%s.json" % D, "w"), indent=1)
