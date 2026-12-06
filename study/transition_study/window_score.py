"""Score the recency-window arm (window/<K>/). -> results/window.json (only if all three models complete)"""
import json, os
from ragk_score import score, W, M

K, out, complete = 5, {}, True
need = sum(len(w["cf"]) for w in W.values())
for nm, m in M.items():
    p = "window/%d/%s.jsonl" % (K, m)
    if not os.path.exists(p):
        complete = False
        continue
    P = {}
    for l in open(p, encoding="utf8"):
        x = json.loads(l)
        P.setdefault(x["k"], x)
    ncf = sum(1 for k in P if k.endswith("|cf"))
    complete &= ncf >= need
    s = score(P)
    out[nm] = {a: round(float(b), 1) for a, b in s.items()}
    out[nm]["complete"] = ncf >= need
    print("win%d %-8s cf %d/%d " % (K, nm, ncf, need) + " ".join("%s %.1f" % (a, b) for a, b in s.items() if a != "n"))
if complete:
    json.dump(out, open("results/window.json", "w"), indent=1)
    print("written results/window.json")
