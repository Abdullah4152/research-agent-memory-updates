"""List counterfactual probes missing from perprobe/*.jsonl for each panel model (arm, world, count)."""
import json, collections
W = json.load(open("data/worlds.json"))
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
D = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]
for m in M:
    have = {json.loads(l)["k"] for l in open("perprobe/" + m.replace("/", "_") + ".jsonl", encoding="utf-8")}
    miss = collections.Counter()
    for w in W:
        for d in D:
            for i in range(len(w["cf"])):
                if "%s|%s|%d|cf" % (w["id"], d, i) not in have:
                    miss[(d, w["id"])] += 1
    print(m.split("/")[1][:14], dict(miss) or "none missing")
