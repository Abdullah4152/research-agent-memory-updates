"""Deterministic scoring; no judge. Failed or unparseable calls count as errors."""
import json, glob, os, re, sys, random, collections
import numpy as np
from run import js
H = os.path.dirname(os.path.abspath(__file__))
W = {w["id"]: w for w in json.load(open(os.path.join(H, "data", "worlds.json")))}
DES = ["full", "rag", "summary", "facts", "verdict", "ledger"]
R = [json.loads(l) for f in glob.glob(os.path.join(H, "raw", "*.jsonl")) for l in open(f, encoding="utf-8")]
P = {}
for f in glob.glob(os.path.join(H, "patched", "*.jsonl")):
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        P[x["key"], x["probe"]] = x["raw"]
for r in R:
    for t in r["states"]:
        if r["states"][t] is None and (r["key"], "state:" + t) in P:
            r["states"][t] = js(P[r["key"], "state:" + t])
    for k in ("recall", "cf"):
        if (r["key"], k + ":20") in P:
            r[k] = P[r["key"], k + ":20"]
    r["unresolved"] = sum(v is None for v in r["states"].values()) + sum(js(r[k]) is None for k in ("recall", "cf"))


def norm(s):
    return str(s).strip().lower()


def get(st, c):
    v = (st or {}).get(c)
    v = v if isinstance(v, dict) else {}
    l = lambda k: sorted(str(x) for x in v.get(k) or []) if isinstance(v.get(k), list) else []
    return norm(v.get("status")), l("for"), l("against")


def score(r):
    w = W[r["world"]]
    T, o = len(w["sessions"]), {}
    cells = list(w["gold"][0])
    G = w["gold"]
    rc = js(r["recall"]) or {}
    ok = []
    for x in w["recall"]:
        try:
            ok.append(abs(float(rc.get(x["source"])) - x["value"]) < .051)
        except Exception:
            ok.append(False)
    o["recall"] = ok
    fin = r["states"].get(str(T))
    o["current"] = [get(fin, c)[0] == G[-1][c]["status"] for c in cells]
    o["support"] = [get(fin, c)[1:] == (G[-1][c]["for"], G[-1][c]["against"]) for c in cells]
    cj = js(r["cf"]) or {}
    o["cf"] = [norm(cj.get("H%d" % (i + 1))) == x["after"] for i, x in enumerate(w["cf"])]
    o["cf_change"] = [a for a, x in zip(o["cf"], w["cf"]) if x["before"] != x["after"]]
    o["cf_same"] = [a for a, x in zip(o["cf"], w["cf"]) if x["before"] == x["after"]]
    o["rows"] = []
    for a, x in zip(o["cf"], w["cf"]):
        i = cells.index(x["cell"])
        o["rows"].append((o["current"][i], o["support"][i], a, x["before"] != x["after"]))
    o["latent"] = [not a for cur, _, a, _ in o["rows"] if cur]
    # transitions on live support: warranted edits made, unwarranted edits avoided
    o["edit"], o["stable"] = [], []
    by = collections.defaultdict(list)
    for t in range(2, T, 2):
        p, q = r["states"].get(str(t)), r["states"].get(str(t + 2))
        for c in cells:
            g0, g1 = G[t - 1][c], G[t + 1][c]
            if g0 != g1:
                e = get(q, c) == (g1["status"], g1["for"], g1["against"])
                o["edit"].append(e)
            else:
                e = get(q, c) == get(p, c) and get(q, c)[0] != "none"
                o["stable"].append(e)
                for k in (set(w["events"][t]) | set(w["events"][t + 1])) & {"pushback", "churn", "duplicate"}:
                    by[k].append(e)
    o["by"] = {k: list(v) for k, v in by.items()}
    return o


def main():
    S = [(r["model"], r["design"], r["world"], score(r), r["errs"]) for r in R]
    K = ["recall", "current", "support", "cf", "cf_change", "cf_same", "latent", "edit", "stable"]
    rng = random.Random(0)
    out = {"n_episodes": len(S), "errs": sum(s[4] for s in S), "unresolved": sum(r["unresolved"] for r in R)}

    def m(rows, k):
        v = [x for s in rows for x in s[3][k]]
        return float(np.mean(v)) if v else float("nan")

    def ci(rows, f, B=2000):
        ws = sorted({s[2] for s in rows})
        bw = {w: [s for s in rows if s[2] == w] for w in ws}
        v = []
        for _ in range(B if len(rows) else 0):
            v.append(f([s for w in rng.choices(ws, k=len(ws)) for s in bw[w]]))
        return [float(np.nanpercentile(v, p)) for p in (2.5, 97.5)]

    tab = {}
    for mod in ["ALL"] + sorted({s[0] for s in S}):
        for d in DES:
            rows = [s for s in S if s[1] == d and mod in ("ALL", s[0])]
            if not rows:
                continue
            tab[mod + "|" + d] = dict(n=len(rows), **{k: m(rows, k) for k in K})
            if mod == "ALL" and "--ci" in sys.argv:
                tab[mod + "|" + d]["ci"] = {k: ci(rows, lambda x, k=k: m(x, k)) for k in K}
            print("%-48s n=%3d " % (mod + "|" + d, len(rows)) + " ".join("%s %.1f" % (k, 100 * tab[mod + "|" + d][k]) for k in K))
    out["table"] = tab
    rows = [x for s in S for x in s[3]["rows"]]
    for name, f in [("cur&sup", lambda x: x[0] and x[1]), ("cur&!sup", lambda x: x[0] and not x[1]), ("!cur", lambda x: not x[0])]:
        v = [x[2] for x in rows if f(x)]
        out["cf_given_" + name] = [float(np.mean(v)) if v else None, len(v)]
        print(name, out["cf_given_" + name])
    for k in ("pushback", "churn", "duplicate"):
        print(k, {d: round(100 * float(np.mean([x for s in S if s[1] == d for x in s[3]["by"].get(k, [])] or [np.nan])), 1) for d in DES})
    print('unresolved probes', out['unresolved'])
    json.dump(out, open(os.path.join(H, "results", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
