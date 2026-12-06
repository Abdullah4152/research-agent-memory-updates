"""Sensitivity of F1-F3 to unresolved outputs and to the single strong model. Reads the same episodes as final_score.py."""
import json, os, random, sys
import numpy as np
from scipy.stats import kendalltau
import score as S
import final_score as F

SUP = "nvidia/nemotron-3.5-super-vl-120b-a12b"
raw = {(r["model"], r["world"], r["design"]): r for r in S.R}


def sample(models):
    return {m: list(F.used[m].items()) for m in models if m in F.used}


def vals(ws, m, d, k, resolved):
    v = []
    for w, des in ws:
        if resolved and k.startswith("cf") and S.js(raw[m, w, d]["cf"]) is None:
            continue
        v += des[d][k]
    return v


def mac(s, d, k, resolved):
    return float(np.nanmean([np.mean(v) if (v := vals(ws, m, d, k, resolved)) else np.nan for m, ws in s.items()]))


def boot(s, f, B=1000):
    rng, v = random.Random(1), []
    for _ in range(B):
        v.append(f({m: rng.choices(ws, k=len(ws)) for m, ws in s.items()}))
    return [round(100 * float(np.nanpercentile(v, p)), 1) for p in (2.5, 97.5)]


def f3(s):
    a = [x[2] for m, ws in s.items() for _, des in ws for d in S.DES for x in des[d]["rows"] if x[0] and x[1]]
    b = [x[2] for m, ws in s.items() for _, des in ws for d in S.DES for x in des[d]["rows"] if x[0] and not x[1]]
    return float(np.mean(a) - np.mean(b)), float(np.mean(a)), float(np.mean(b)), len(a), len(b)


o = {}
for name, models in (("all", list(F.used)), ("no_super", [m for m in F.used if m != SUP]), ("super", [SUP]),
                     *((m.split("/")[-1], [m]) for m in F.used)):
    s = sample(models)
    e = {}
    for k in ("current", "cf"):
        for res in (False, True):
            g = lambda x: mac(x, "ledger", k, res) - mac(x, "verdict", k, res)
            e["L-V_%s_%s" % (k, "resolved" if res else "aserror")] = [round(100 * g(s), 1)] + boot(s, g)
    # is the CF gap larger than the current-status gap? (difference in differences: the substantive content of P3)
    for res in (False, True):
        g = lambda x: (mac(x, "ledger", "cf", res) - mac(x, "verdict", "cf", res)) - (mac(x, "ledger", "current", res) - mac(x, "verdict", "current", res))
        e["DiD_%s" % ("resolved" if res else "aserror")] = [round(100 * g(s), 1)] + boot(s, g)
    p = f3(s)
    e["F3"] = [round(100 * p[0], 1)] + boot(s, lambda x: f3(x)[0]) + [round(100 * p[1], 1), round(100 * p[2], 1), p[3], p[4]]
    # F3 without designs that cannot store sources (association must not be verdict-by-construction)
    o[name] = e
D4 = [d for d in S.DES if d not in ("verdict",)]
for name, models in (("all", list(F.used)), ("no_super", [m for m in F.used if m != SUP])):
    s = sample(models)
    a = [x[2] for m, ws in s.items() for _, des in ws for d in D4 for x in des[d]["rows"] if x[0] and x[1]]
    b = [x[2] for m, ws in s.items() for _, des in ws for d in D4 for x in des[d]["rows"] if x[0] and not x[1]]
    o[name]["F3_no_verdict"] = [round(100 * np.mean(a), 1), round(100 * np.mean(b), 1), len(a), len(b)]
# pre-patch (original 6k budget) current status for Super full history: score again without patches
P, S.P = dict(S.P), {}
o["super_full_prepatch_note"] = "unresolved probes before patching are counted from raw/: see count below"
n = [0, 0]
for l in open(os.path.join(S.H, "raw", SUP.replace("/", "_") + ".jsonl"), encoding="utf-8"):
    r = json.loads(l)
    if r["design"] == "full" and r["world"] in F.used[SUP]:
        n[0] += 1
        n[1] += r["states"].get("20") is None
o["super_full_final_state_unresolved_prepatch"] = n
json.dump(o, open(os.path.join(S.H, "results", "sensitivity.json"), "w"), indent=1)
for a, b in o.items():
    print(a, json.dumps(b))
