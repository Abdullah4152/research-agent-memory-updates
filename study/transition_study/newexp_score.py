"""Round-19 experiments: prompt sweep at two caps, real retraction worlds (r1-r6) at two caps, format-matched oracle, Mem0 library.
Reads one-probe-per-call records (k, gold, a[, before]) and writes results/newexp.json. World-clustered bootstrap for pairs."""
import json, os, glob, random, itertools, collections
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
RC = os.path.join(H, "..", "realcase")
KO = os.path.join(H, "..", "..", "outputs")
M = {"Super": "nvidia_nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia_nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai_minimax-m3.1-flash"}
WF = {w["id"]: w for w in json.load(open(os.path.join(H, "data", "worlds.json")))}
WR = {w["id"]: w for f in ("worlds.json", "worlds2.json") for w in json.load(open(os.path.join(RC, "data", f)))}
rng = random.Random(7)


def recs(path, design=None):
    """yield (world, i, kind, gold, a) from a probes file; design filters perprobe-style keys world|design|i|kind."""
    if not os.path.exists(path):
        return []
    out, seen = [], set()
    for l in open(path, encoding="utf-8"):
        x = json.loads(l)
        p = x["k"].split("|")
        if len(p) == 4:
            if design is None or p[1] != design:
                continue
            p = [p[0], p[2], p[3]]
        if x["k"] in seen:
            continue
        seen.add(x["k"])
        out.append((p[0], int(p[1]), p[2], x["gold"], str(x["a"]).strip().lower()))
    return out


def cells(R, W):
    C = collections.defaultdict(lambda: collections.defaultdict(list))
    for wid, i, kind, g, a in R:
        if wid not in W:
            continue
        ok = a == g
        if kind == "cur":
            C[wid]["cur"].append(ok)
        else:
            before = W[wid]["cf"][i]["before"]
            C[wid]["chg" if before != g else "same"].append(ok)
            C[wid]["chg_nc" if before != g else "same_nc"].append(ok or (before == g and a == "undetermined"))
            C[wid]["und"].append(a == "undetermined")
            C[wid]["wr"].append(not ok and a != "undetermined")
    return C


def agg(C, ws):
    P = collections.defaultdict(list)
    for w in ws:
        for k, v in C[w].items():
            P[k] += v
    m = lambda k: 100 * float(np.mean(P[k])) if P[k] else float("nan")
    return dict(cur=m("cur"), bal=(m("chg") + m("same")) / 2, bal_nc=(m("chg_nc") + m("same_nc")) / 2, und=m("und"), wrong=m("wr"),
                n=len(P["chg"]) + len(P["same"]))


def pair(Ca, Cb, nboot=2000):
    ws = sorted(set(Ca) & set(Cb))
    if len(ws) < 3:
        return None
    d = lambda s, f: agg(Ca, s)[f] - agg(Cb, s)[f]
    B = [rng.choices(ws, k=len(ws)) for _ in range(nboot)]
    r = dict(worlds=len(ws))
    for f in ("cur", "bal", "bal_nc"):
        bs = [x for x in (d(s, f) for s in B) if x == x]
        r[f] = round(d(ws, f), 1)
        r[f + "_ci"] = [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)]
    return r


sep = lambda c: c[0] > 0 or c[1] < 0
out = {}

# ---------------------------------------------------------------- A. prompt sweep (neutral write prompts) at 4,000 and 1,000 characters
SW = {}
for nm, ms in M.items():
    pp = os.path.join(H, "perprobe", ms + ".jsonl")
    for d in ("summary", "facts"):
        SW[(4000, d, nm)] = cells(recs(pp, d), WF)
    for v in ("notebook", "core"):
        SW[(4000, v, nm)] = cells(recs(os.path.join(H, "prompts3", v, ms + ".probes.jsonl")), WF)
    for v in ("notebook", "summary"):
        SW[(1000, v, nm)] = cells(recs(os.path.join(H, "capped", "1000", v, ms + ".probes.jsonl")), WF)
    for cap in (1000, 4000):
        for f in glob.glob(os.path.join(H, "sweep", str(cap), "*", ms + ".probes.jsonl")):
            SW[(cap, f.split(os.sep)[-2], nm)] = cells(recs(f), WF)
    SW[(0, "transcript", nm)] = cells(recs(pp, "full"), WF)
SW = {k: v for k, v in SW.items() if sum(len(x["chg"]) + len(x["same"]) for x in v.values()) >= 150}
out["sweep"] = {"%d|%s|%s" % k: {a: round(b, 1) for a, b in agg(v, sorted(v)).items()} for k, v in SW.items()}
prs = []
for cap in (1000, 4000):
    for nm in M:
        vs = sorted(v for (c, v, n) in SW if c == cap and n == nm)
        for a, b in itertools.combinations(vs, 2):
            r = pair(SW[(cap, a, nm)], SW[(cap, b, nm)])
            if r:
                prs.append(dict(cap=cap, model=nm, a=a, b=b, **r))
out["sweep_pairs"] = prs

# ---------------------------------------------------------------- B. real retraction worlds r1-r6
RD = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]
REAL = {}
for cap, srcs in ((4000, [os.path.join(RC, "perprobe"), os.path.join(KO, "memexp-a", "rc4000", "perprobe")]),
                  (1000, [os.path.join(KO, "memexp-a", "rc1000", "perprobe")])):
    for nm, ms in M.items():
        for d in RD:
            R = []
            for s in srcs:
                R += recs(os.path.join(s, ms + ".jsonl"), d)
            C = cells(R, WR)
            if C:
                REAL[(cap, d, nm)] = C
out["real"] = {"%d|%s|%s" % k: dict(worlds=len(v), **{a: round(b, 1) for a, b in agg(v, sorted(v)).items()}) for k, v in REAL.items()}
rp = []
for cap in (4000, 1000):
    for nm in M:
        ds = [d for d in RD if d not in ("oracle", "none") and (cap, d, nm) in REAL]
        for a, b in itertools.combinations(ds, 2):
            r = pair(REAL[(cap, a, nm)], REAL[(cap, b, nm)])
            if r:
                rp.append(dict(cap=cap, model=nm, a=a, b=b, **r))
out["real_pairs"] = rp

# ---------------------------------------------------------------- C. format-matched oracle, D. Mem0 library
FO = {}
for f in ("prose", "facts", "ledger"):
    for nm, ms in M.items():
        for base in (os.path.join(H, "fmtoracle"), os.path.join(KO, "memexp-a", "ts", "fmtoracle")):
            p = os.path.join(base, f, ms + ".jsonl")
            if os.path.exists(p):
                FO[(f, nm)] = cells(recs(p), WF)
out["fmtoracle"] = {"%s|%s" % k: {a: round(b, 1) for a, b in agg(v, sorted(v)).items()} for k, v in FO.items()}
MZ = {}
for nm, ms in M.items():
    p = os.path.join(KO, "memexp-c", "ts", "mem0lib", ms + ".jsonl")
    if os.path.exists(p):
        MZ[nm] = cells(recs(p), WF)
out["mem0"] = {nm: dict(worlds=len(v), **{a: round(b, 1) for a, b in agg(v, sorted(v)).items()}) for nm, v in MZ.items()}
mp = []
for nm in MZ:
    for d in ("full", "ledger", "facts", "summary"):
        r = pair(MZ[nm], cells(recs(os.path.join(H, "perprobe", M[nm] + ".jsonl"), d), WF))
        if r:
            mp.append(dict(model=nm, a="mem0", b=d, **r))
out["mem0_pairs"] = mp
json.dump(out, open(os.path.join(H, "results", "newexp.json"), "w"), indent=1)

for k, v in sorted(out["sweep"].items()):
    print("sweep", k, v)
for k, v in sorted(out["real"].items()):
    print("real", k, v)
for k, v in sorted(out["fmtoracle"].items()):
    print("fmt", k, v)
for k, v in out["mem0"].items():
    print("mem0", k, v)
for name in ("sweep_pairs", "real_pairs", "mem0_pairs"):
    P = out[name]
    for conv in ("bal", "bal_nc"):
        n_t = sum(1 for p in P if not sep(p["cur_ci"]))
        n_ts = sum(1 for p in P if not sep(p["cur_ci"]) and sep(p[conv + "_ci"]))
        n_cs = sum(1 for p in P if sep(p["cur_ci"]) and not sep(p[conv + "_ci"]))
        n_rev = sum(1 for p in P if sep(p["cur_ci"]) and sep(p[conv + "_ci"]) and (p["cur"] > 0) != (p[conv] > 0))
        print(name, conv, "pairs", len(P), "tied on cur", n_t, "of which probes separate", n_ts, "| cur-only", n_cs, "| reversed", n_rev)
