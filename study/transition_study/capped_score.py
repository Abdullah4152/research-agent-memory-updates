"""Score the binding-cap arm (capped/<CAP>/<variant>/) and compare designs on current status vs counterfactual probes,
with world-clustered bootstrap intervals for pairwise differences. -> results/capped.json (only if complete on all three models)"""
import json, os, random, itertools, collections
import numpy as np

CAP = int(os.environ.get("CAP", "1000"))
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
M = {"Super": "nvidia_nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia_nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai_minimax-m3.1-flash"}
V = ["notebook", "summary", "ledger"]
need = sum(len(w["cf"]) for w in W.values())


def load(v, m):
    p = "capped/%d/%s/%s.probes.jsonl" % (CAP, v, m)
    R = collections.defaultdict(lambda: {"cur": [], "chg": [], "same": [], "und": [], "wr": []})
    if not os.path.exists(p):
        return None, 0
    seen = set()
    for l in open(p, encoding="utf8"):
        x = json.loads(l)
        if x["k"] in seen:
            continue
        seen.add(x["k"])
        wid, i, kind = x["k"].split("|")
        ok = x["a"] == x["gold"]
        if kind == "cur":
            R[wid]["cur"].append(ok)
        else:
            R[wid]["chg" if x["before"] != x["gold"] else "same"].append(ok)
            R[wid]["und"].append(x["a"] == "undetermined")
            R[wid]["wr"].append(not ok and x["a"] != "undetermined")
    return R, sum(len(r["chg"]) + len(r["same"]) for r in R.values())


def agg(R, ws):
    pool = collections.defaultdict(list)
    for w in ws:
        for k, v in R[w].items():
            pool[k] += v
    m = lambda k: 100 * np.mean(pool[k]) if pool[k] else float("nan")
    return dict(cur=m("cur"), bal=(m("chg") + m("same")) / 2, und=m("und"), wrong=m("wr"))


out, complete, rng = {"cap": CAP, "scores": {}, "pairs": [], "complete": []}, True, random.Random(5)
for nm, m in M.items():
    Rs, ok = {}, True
    for v in V:
        R, n = load(v, m)
        if R is None or n < need:
            complete = ok = False
            print(nm, v, "incomplete", n, need)
            if R is None:
                continue
        Rs[v] = R
        out["scores"]["%s|%s" % (v, nm)] = {k: round(float(a), 1) for k, a in agg(R, sorted(R)).items()}
        print(nm, v, out["scores"]["%s|%s" % (v, nm)])
    if len(Rs) < 3 or not ok:
        continue
    out["complete"].append(nm)
    ws = sorted(set.intersection(*[set(R) for R in Rs.values()]))
    boots = [rng.choices(ws, k=len(ws)) for _ in range(2000)]
    for a, b in itertools.combinations(V, 2):
        d = lambda s, f: agg(Rs[a], s)[f] - agg(Rs[b], s)[f]
        row = dict(model=nm, a=a, b=b)
        for f in ("cur", "bal"):
            bs = [d(s, f) for s in boots]
            row[f] = round(float(d(ws, f)), 1)
            row[f + "_ci"] = [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)]
        out["pairs"].append(row)
        print("  ", row)
if out["complete"]:
    json.dump(out, open("results/capped.json", "w"), indent=1)
    print("written results/capped.json")
