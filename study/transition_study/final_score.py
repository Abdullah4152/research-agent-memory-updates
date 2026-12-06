"""Paper numbers. Only worlds where a model finished all six designs; models weighted equally; world-clustered bootstrap.
Also tests the falsifiers F1-F3 in PREDICTIONS.md. Episode fragments from stopped runs are listed but not scored."""
import json, os, random, collections
import numpy as np
from scipy.stats import kendalltau
import score as S

K = ["recall", "current", "support", "cf", "cf_change", "cf_same", "latent", "edit", "stable"]
by = collections.defaultdict(lambda: collections.defaultdict(dict))
unres = collections.Counter()
for r in S.R:
    by[r["model"]][r["world"]][r["design"]] = S.score(r)
    unres[r["model"], r["design"]] += r["unresolved"]
full = {m: {w: d for w, d in ws.items() if len(d) == 6} for m, ws in by.items()}
used = {m: ws for m, ws in full.items() if len(ws) >= 5}
if os.environ.get("PANEL"):
    used = {m: ws for m, ws in used.items() if m in os.environ["PANEL"].split(",")}
out = {"used": {m: len(ws) for m, ws in used.items()},
       "excluded_episodes": {m: sum(map(len, ws.values())) for m, ws in by.items() if m not in used},
       "unresolved": {"|".join(k): v for k, v in unres.items() if v and k[0] in used}}


def mean(ws, d, k):
    v = [x for w in ws for x in w[d][k]]
    return float(np.mean(v)) if v else float("nan")


def macro(sample, d, k):
    return float(np.nanmean([mean(ws, d, k) for ws in sample.values()]))


rng = random.Random(0)
point = {m: list(ws.values()) for m, ws in used.items()}
boots = [{m: rng.choices(ws, k=len(ws)) for m, ws in point.items()} for _ in range(1000)]


def ci(f):
    v = [f(b) for b in boots]
    return [round(100 * float(np.nanpercentile(v, p)), 1) for p in (2.5, 97.5)]


out["macro"] = {d: {k: [round(100 * macro(point, d, k), 1)] + ci(lambda b: macro(b, d, k)) for k in K} for d in S.DES}
out["per_model"] = {m: {d: {k: round(100 * mean(ws, d, k), 1) for k in K} for d in S.DES} for m, ws in point.items()}

# F1: do recall / current status order the designs as counterfactual accuracy does?
out["F1_tau_vs_cf"] = {m: {k: round(float(kendalltau([mean(ws, d, k) for d in S.DES], [mean(ws, d, "cf") for d in S.DES])[0]), 2)
                           for k in ("recall", "current", "support")} for m, ws in point.items()}
out["F1_best_design"] = {m: {k: max(S.DES, key=lambda d: np.nan_to_num(mean(ws, d, k))) for k in ("recall", "current", "cf")} for m, ws in point.items()}
# F2: ledger minus verdict
out["F2_ledger_minus_verdict"] = {k: [round(100 * (macro(point, "ledger", k) - macro(point, "verdict", k)), 1)]
                                  + ci(lambda b: macro(b, "ledger", k) - macro(b, "verdict", k)) for k in ("current", "cf", "cf_change", "cf_same")}


# F3: among correct current statuses, counterfactual accuracy with vs without a correct support set
def f3(sample):
    a = [x[2] for ws in sample.values() for w in ws for d in S.DES for x in w[d]["rows"] if x[0] and x[1]]
    b = [x[2] for ws in sample.values() for w in ws for d in S.DES for x in w[d]["rows"] if x[0] and not x[1]]
    return (float(np.mean(a)) - float(np.mean(b)), float(np.mean(a)), float(np.mean(b)), len(a), len(b))


p = f3(point)
out["F3"] = dict(diff=round(100 * p[0], 1), ci=ci(lambda b: f3(b)[0]), with_support=round(100 * p[1], 1), without=round(100 * p[2], 1), n=[p[3], p[4]])
# F3 again, only on episodes whose counterfactual reply parsed (an empty or unparsable reply is wrong on both
# the support set and the counterfactual, which inflates the association)
from run import js as _js
_ok = {(r["model"], r["world"], r["design"]) for r in S.R if _js(r["cf"]) is not None}
_rows = collections.defaultdict(list)
for m, ws in used.items():
    for w, dd in ws.items():
        for d in S.DES:
            if (m, w, d) in _ok:
                _rows[(m, w)] += dd[d]["rows"]
def _f3(keys):
    a = [x[2] for k in keys for x in _rows[k] if x[0] and x[1]]; b = [x[2] for k in keys for x in _rows[k] if x[0] and not x[1]]
    return float(np.mean(a)) - float(np.mean(b)), float(np.mean(a)), float(np.mean(b)), len(a), len(b)
_keys = list(_rows); _p = _f3(_keys); _r = random.Random(0)
_bs = [_f3(_r.choices(_keys, k=len(_keys)))[0] for _ in range(1000)]
_n = sum(1 for m, ws in used.items() for w in ws for d in S.DES)
out["F3_resolved"] = dict(diff=round(100 * _p[0], 1), ci=[round(100 * float(np.percentile(_bs, q)), 1) for q in (2.5, 97.5)],
                          with_support=round(100 * _p[1], 1), without=round(100 * _p[2], 1), n=[_p[3], _p[4]],
                          episodes=sum(1 for m, ws in used.items() for w in ws for d in S.DES if (m, w, d) in _ok), of=_n)
json.dump(out, open(os.path.join(S.H, "results", "final.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_model"}, indent=1))
