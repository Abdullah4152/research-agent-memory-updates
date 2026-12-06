"""Round-10 analyses. (a) prompts3: two more neutral write prompts (notebook, core memory), scored like factsrc.
(b) realized events scored as an unbalanced update benchmark would (status-changing events only) vs balanced. -> results/r10.json"""
import json, os, collections
import numpy as np

W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
M = {"Super": "nvidia_nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia_nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai_minimax-m3.1-flash"}
out = {"prompts": {}, "realized": {}}


def score(P):
    ch, sm, und, wr, cur = [], [], [], [], []
    for k, x in P.items():
        wid, i, kind = k.split("|")
        c = W[wid]["cf"][int(i)]
        if kind == "cur":
            cur.append(x["a"] == x["gold"])
            continue
        ok = x["a"] == x["gold"]
        (ch if c["before"] != c["after"] else sm).append(ok)
        und.append(x["a"] == "undetermined")
        wr.append(not ok and x["a"] != "undetermined")
    return dict(cur=100 * np.mean(cur), bal=50 * (np.mean(ch) + np.mean(sm)), und=100 * np.mean(und), wrong=100 * np.mean(wr), n=len(und))


for v in ("notebook", "core"):
    for nm, m in M.items():
        P = {}
        for l in open("prompts3/%s/%s.probes.jsonl" % (v, m), encoding="utf8"):
            x = json.loads(l)
            P.setdefault(x["k"], x)
        s = score(P)
        out["prompts"]["%s|%s" % (v, nm)] = {k: round(float(a), 1) for k, a in s.items()}
        print("%-8s %-8s cur %5.1f bal %5.1f und %5.1f wrong %5.1f n %d" % (v, nm, s["cur"], s["bal"], s["und"], s["wrong"], s["n"]))

# (b) realized: balanced vs change-only accuracy per design
DES = ["full", "rag", "summary", "facts", "verdict", "ledger"]
for nm, m in M.items():
    R = {}
    for l in open("realized/%s.jsonl" % m, encoding="utf8"):
        x = json.loads(l)
        R.setdefault(x["k"], x)
    acc = collections.defaultdict(lambda: [[], []])
    for k, x in R.items():
        wid, d, i, _ = k.split("|")
        c = W[wid]["cf"][int(i)]
        acc[d][0 if c["before"] != c["after"] else 1].append(x["a"] == x["gold"])
    res = {}
    for d in DES:
        chg, same = acc[d]
        res[d] = dict(change_only=round(100 * np.mean(chg), 1), same_only=round(100 * np.mean(same), 1), bal=round(50 * (np.mean(chg) + np.mean(same)), 1))
    out["realized"][nm] = res
    print(nm, "  ".join("%s chg %.0f same %.0f bal %.0f" % (d, r["change_only"], r["same_only"], r["bal"]) for d, r in res.items()))
json.dump(out, open("results/r10.json", "w"), indent=1)
