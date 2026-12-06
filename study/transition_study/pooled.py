"""Status-changing-only vs balanced scoring, pooling the main one-probe-per-call probes (retractions, corrections) with probes2
(new observations = status-changing; duplicates and evidence-free objections = status-preserving). Equal weight per event type
within each half. World-clustered bootstrap for pairwise differences. -> results/pooled.json"""
import json, random, collections
import numpy as np

W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
M = {"Super": "nvidia_nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia_nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai_minimax-m3.1-flash"}
DES = ["full", "rag", "summary", "facts", "verdict", "ledger"]
CHG, PRES = ("retcor_chg", "observation"), ("retcor_same", "duplicate", "pressure")


def load(m):
    R = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))  # world -> design -> type -> [ok]
    seen = set()
    for l in open("perprobe/%s.jsonl" % m, encoding="utf8"):
        x = json.loads(l)
        if x["k"] in seen:
            continue
        seen.add(x["k"])
        wid, d, i, kind = x["k"].split("|")
        if kind != "cf" or d not in DES:
            continue
        c = W[wid]["cf"][int(i)]
        R[wid][d]["retcor_chg" if c["before"] != c["after"] else "retcor_same"].append(x["a"] == x["gold"])
    seen = set()
    for l in open("probes2/%s.jsonl" % m, encoding="utf8"):
        x = json.loads(l)
        if x["k"] in seen:
            continue
        seen.add(x["k"])
        wid, d, i, typ = x["k"].split("|")
        if d in DES:
            R[wid][d][typ].append(x["a"] == x["gold"])
    return R


def scores(R, ws, d):
    pool = collections.defaultdict(list)
    for w in ws:
        for typ, v in R[w][d].items():
            pool[typ] += v
    chg = np.mean([np.mean(pool[t]) for t in CHG])
    pres = np.mean([np.mean(pool[t]) for t in PRES])
    return 100 * chg, 100 * (chg + pres) / 2


out = {}
rng = random.Random(3)
for nm, m in M.items():
    R = load(m)
    ws = sorted(R)
    pt = {d: scores(R, ws, d) for d in DES}
    out[nm] = {"points": {d: [round(a, 1) for a in v] for d, v in pt.items()}, "pairs": {}}
    boots = [rng.choices(ws, k=len(ws)) for _ in range(2000)]
    for a, b in (("rag", "verdict"), ("rag", "facts"), ("rag", "summary"), ("rag", "ledger")):
        bs = np.array([[x - y for x, y in zip(scores(R, s, a), scores(R, s, b))] for s in boots])
        d0 = [x - y for x, y in zip(pt[a], pt[b])]
        out[nm]["pairs"]["%s-%s" % (a, b)] = dict(chg=round(d0[0], 1), chg_ci=[round(float(np.percentile(bs[:, 0], p)), 1) for p in (2.5, 97.5)],
                                                   bal=round(d0[1], 1), bal_ci=[round(float(np.percentile(bs[:, 1], p)), 1) for p in (2.5, 97.5)])
    print(nm, json.dumps(out[nm]["pairs"]))
json.dump(out, open("results/pooled.json", "w"), indent=1)
