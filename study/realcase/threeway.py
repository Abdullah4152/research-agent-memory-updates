"""Three-way outcomes after one hypothetical event (correct / undetermined / wrong), per arm and model, on the panel worlds,
split by status-changing vs status-preserving probes; and how often written memories reach the 4,000-character cap.
-> results/threeway.json"""
import json, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W = {w["id"]: w for w in json.load(open(os.path.join(HERE, "data", "worlds.json")))}
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
ARMS = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none", "mem0", "zep", "letta", "notes"]
out = {}
for m in M:
    rows = {}
    for sub, suf in (("perprobe", ".jsonl"), ("systems", ".probes.jsonl")):
        f = os.path.join(HERE, sub, m.replace("/", "_") + suf)
        if os.path.exists(f):
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                rows.setdefault(r["k"], r)
    for a in ARMS:
        c = collections.Counter()
        for wid, w in W.items():
            for i, p in enumerate(w["cf"]):
                r = rows.get("%s|%s|%d|cf" % (wid, a, i))
                if r is None:
                    continue
                ch = "chg" if p["before"] != p["after"] else "same"
                ans = r["a"]
                o = "abst" if ans == "undetermined" else ("ok" if ans == p["after"] else "wrong")
                c[(ch, o)] += 1
        if not c:
            continue
        res = {}
        for ch in ("chg", "same"):
            n = sum(v for (k, _), v in c.items() if k == ch)
            res[ch] = {o: round(100.0 * c[(ch, o)] / n, 1) for o in ("ok", "abst", "wrong")} if n else None
        n = sum(c.values())
        res["all"] = {o: round(100.0 * sum(v for (_, k), v in c.items() if k == o) / n, 1) for o in ("ok", "abst", "wrong")}
        res["n"] = n
        out.setdefault(a, {})[m] = res
# cap usage of written memories (final memory per episode)
cap = {}
for m in M:
    L = collections.defaultdict(list)
    for l in open(os.path.join(HERE, "raw", m.replace("/", "_") + ".jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["mems"] and r["world"] in W:
            L[r["design"]].append(len(r["mems"][-1]))
    cap[m] = {d: dict(mean=round(float(np.mean(v))), max=max(v), at_cap=sum(x >= 3990 for x in v), n=len(v)) for d, v in L.items()}
out["_cap"] = cap
json.dump(out, open(os.path.join(HERE, "results", "threeway.json"), "w"), indent=1)
for a in ARMS:
    if a in out:
        print("%-8s " % a + " | ".join("%s ok %5.1f abst %5.1f wrong %5.1f" % (m.split("/")[1][:6], out[a][m]["all"]["ok"], out[a][m]["all"]["abst"], out[a][m]["all"]["wrong"]) for m in M if m in out[a]))
for m in M:
    print(m.split("/")[1][:10], cap[m])
