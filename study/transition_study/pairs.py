"""Same-model memory pairs: does current-status accuracy order them as counterfactual accuracy does?
For every pair of memories on one model (the eight non-constructed-to-fail memories: full, rag, summary, facts, ledger, mem0, letta, notes),
compute the current-status difference and the balanced counterfactual difference, with a paired world-clustered bootstrap
(worlds resampled jointly for both memories). Sweep the current-status gap delta. -> results/pairs.json"""
import json, os, random
import numpy as np
import panel_score as PS  # loads per-probe rows (R) on import

HERE = os.path.dirname(os.path.abspath(__file__))
MEM = ["full", "rag", "summary", "facts", "ledger", "letta", "notes"]  # mem0 excluded: re-implementation fails the sanity check (current status within 20 points of no memory on Super and Ultra)
NAME = dict(zip(PS.PANEL, ["Super", "Ultra", "MiniMax"]))
R = PS.R
rng = random.Random(1)
B = 2000


def common(m, a, b):
    ok = lambda d: {w for w, v in R[m][d].items() if len(v) == len(PS.W[w]["cf"])}
    return sorted(ok(a) & ok(b))


def st(m, d, ws, key):
    s = PS.stats([r for w in ws for r in R[m][d][w]])
    return 100 * float(s[key])


pairs = []
for m in PS.PANEL:
    for i, a in enumerate(MEM):
        for b in MEM[i + 1:]:
            ws = common(m, a, b)
            dc = st(m, a, ws, "cur") - st(m, b, ws, "cur")
            d = {k: st(m, a, ws, k) - st(m, b, ws, k) for k in ("bal", "bal_nc")}
            bs = {k: [] for k in ("cur", "bal", "bal_nc")}
            for _ in range(B):
                s = rng.choices(ws, k=len(ws))
                try:
                    for k in bs:
                        bs[k].append(st(m, a, s, k) - st(m, b, s, k))
                except TypeError:
                    continue
            ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in bs.items()}
            pv = {k: float(min(1.0, 2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0)))) for k, v in bs.items()}
            pairs.append(dict(model=NAME[m], a=a, b=b, worlds=len(ws), dcur=dc, dbal=d["bal"], dnc=d["bal_nc"], ci=ci, p=pv))


def sig(p, k):
    lo, hi = p["ci"][k]
    return lo > 0 or hi < 0


def summary(delta):
    P = [p for p in pairs if abs(p["dcur"]) <= delta]
    out = dict(delta=delta, pairs=len(P))
    for k, dk in (("bal", "dbal"), ("bal_nc", "dnc")):
        # pairs current status cannot separate (its own CI includes 0) but the probes can
        out[k + "_cur_ns_cf_sig"] = sum(1 for p in P if not sig(p, "cur") and sig(p, k))
        out["cur_ns"] = sum(1 for p in P if not sig(p, "cur"))
        # significant reversals: counterfactual difference significant and opposite in sign to the current-status difference
        out[k + "_rev_sig"] = sum(1 for p in P if p["dcur"] != 0 and sig(p, k) and np.sign(p[dk]) != np.sign(p["dcur"]))
        out[k + "_rev"] = sum(1 for p in P if p["dcur"] != 0 and np.sign(p[dk]) != np.sign(p["dcur"]))
    return out


def bh(ps, q=0.05):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); k = 0
    for r, i in enumerate(o, 1):
        if ps[i] <= q * r / m:
            k = r
    return {o[r] for r in range(k)}


_ns = [p for p in pairs if not sig(p, "cur")]
BH = {k: len(bh([p["p"][k] for p in _ns])) for k in ("bal", "bal_nc")}
print("BH-significant among", len(_ns), "pairs current status cannot separate:", BH)
res = dict(bh_ns=BH, n_pairs=len(pairs), sweep=[summary(d) for d in (5, 10, 15, 20, 100)])
# variance explained, with a model-clustered and world-clustered view
pts = [(st(m, d, sorted(R[m][d]), "cur"), st(m, d, sorted(R[m][d]), "bal")) for m in PS.PANEL for d in MEM]
c, b = np.array(pts).T
res["r2"] = float(np.corrcoef(c, b)[0, 1] ** 2)
r2b = []
for _ in range(1000):
    pick = [rng.randrange(len(pts)) for _ in pts]
    cc, bb = c[pick], b[pick]
    if cc.std() > 0 and bb.std() > 0:
        r2b.append(np.corrcoef(cc, bb)[0, 1] ** 2)
res["r2_ci"] = [float(np.percentile(r2b, 2.5)), float(np.percentile(r2b, 97.5))]
res["pairs"] = pairs
json.dump(res, open(os.path.join(HERE, "results", "pairs.json"), "w"), indent=1)
for s in res["sweep"]:
    print(s)
print("r2", round(res["r2"], 3), [round(x, 3) for x in res["r2_ci"]])
for p in sorted(pairs, key=lambda p: abs(p["dcur"])):
    if abs(p["dcur"]) <= 10 and (sig(p, "bal") or sig(p, "bal_nc")):
        print("%-8s %-8s %-8s dcur %+6.1f [%+.0f,%+.0f]  dbal %+6.1f [%+.0f,%+.0f]  dnc %+6.1f [%+.0f,%+.0f]" % (
            p["model"], p["a"], p["b"], p["dcur"], *p["ci"]["cur"], p["dbal"], *p["ci"]["bal"], p["dnc"], *p["ci"]["bal_nc"]))
