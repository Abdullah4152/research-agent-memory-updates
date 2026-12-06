"""Fixed-history support question vs counterfactual probes, on the same stored memories.
Support accuracy = batched run's 'which live sources support this cell' (scored on source ids, no judge).
For every same-model pair that current status cannot separate (results/pairs.json), does the support question separate it too,
and in the same direction as the probes? -> results/supq.json"""
import json, random
import numpy as np
import final_score as F

NAME = {"Super": "nvidia/nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia/nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai/minimax-m3.1-flash"}
P = json.load(open("results/pairs.json"))["pairs"]
inc = lambda c: c[0] <= 0 <= c[1]
tie = [x for x in P if inc(x["ci"]["cur"])]
rng = random.Random(1)
rows = []
for x in tie:
    m = NAME[x["model"]]
    ws = F.used[m]
    if x["a"] not in F.S.DES or x["b"] not in F.S.DES:
        rows.append(dict(model=x["model"], a=x["a"], b=x["b"], covered=False))
        continue
    wl = [w for w in ws.values()]
    d = lambda sample: F.mean(sample, x["a"], "support") - F.mean(sample, x["b"], "support")
    pt = d(wl)
    bs = [d(rng.choices(wl, k=len(wl))) for _ in range(2000)]
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    rows.append(dict(model=x["model"], a=x["a"], b=x["b"], covered=True, dsup=100 * pt, ci=[100 * ci[0], 100 * ci[1]],
                     dbal=x["dbal"], bal_sep=not inc(x["ci"]["bal"]), sup_sep=not inc(ci), same_sign=bool(np.sign(pt) == np.sign(x["dbal"]))))
cov = [r for r in rows if r["covered"]]
s = dict(n_tied=len(tie), n_covered=len(cov),
         bal_sep=sum(r["bal_sep"] for r in cov), sup_sep=sum(r["sup_sep"] for r in cov),
         both=sum(r["bal_sep"] and r["sup_sep"] for r in cov),
         sup_only=sum(r["sup_sep"] and not r["bal_sep"] for r in cov),
         bal_only=sum(r["bal_sep"] and not r["sup_sep"] for r in cov),
         agree_sign_when_both=sum(r["same_sign"] for r in cov if r["bal_sep"] and r["sup_sep"]),
         median_abs_bal_all=float(np.median([abs(x["dbal"]) for x in tie])),
         median_abs_nc_all=float(np.median([abs(x["dnc"]) for x in tie])))
for r in cov:
    print("%-8s %-8s %-8s sup %+6.1f [%+6.1f %+6.1f] bal %+6.1f  supsep %s balsep %s" % (r["model"], r["a"], r["b"], r["dsup"], *r["ci"], r["dbal"], r["sup_sep"], r["bal_sep"]))
print(s)
json.dump(dict(summary=s, rows=rows), open("results/supq.json", "w"), indent=1)
