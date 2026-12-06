"""Round-21 experiments, scored exactly as panel_score.py / pairs.py (same row construction, same balanced accuracy, same paired
world-clustered bootstrap), without overwriting their outputs.
  D. Mistral Large 4 (a third model family) on the main study: seven memories, 21 same-model pairs, 2x2 agreement table.
  E. Long histories (every session padded to ~32,000 characters with neutral filler; ~640,000 characters per world, beyond a
     128k-token reading window; the transcript arm reads the most recent 400,000 characters) on all four models.
python lastexp_score.py  -> results/lastexp.json"""
import json, os, random, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KO = os.path.join(HERE, "..", "..", "outputs")
W = {w["id"]: w for w in json.load(open(os.path.join(HERE, "data", "worlds.json")))}
MEM = ["full", "rag", "summary", "facts", "ledger", "letta", "notes"]
ARMS = ["full", "rag", "summary", "facts", "verdict", "ledger", "letta", "notes", "oracle", "none"]
MI = "mistralai/mistral-large-4-1t-a52b"
PANEL = {"Super": "nvidia/nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia/nemotron-3-ultra-550b-a55b",
         "MiniMax": "minimaxai/minimax-m3.1-flash", "Mistral": MI}
B = 2000


def load(base, m):
    A = {}
    for sub, suf in (("perprobe", ".jsonl"), ("systems", ".probes.jsonl")):
        f = os.path.join(base, sub, m.replace("/", "_") + suf)
        if os.path.exists(f):
            for l in open(f, encoding="utf8"):
                x = json.loads(l)
                A[x["k"]] = x
    cur = {}
    for k, x in A.items():
        w, d, i, kind = k.split("|")
        if kind == "cur":
            cur.setdefault((w, d), []).append(x)
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, x in A.items():
        w, d, i, kind = k.split("|")
        if kind != "cf":
            continue
        c = W[w]["cf"][int(i)]
        cu = [y for y in cur.get((w, d), []) if y["q"].endswith(c["cell"] + "?")]
        a = str(x["a"]).strip().lower()
        rows[d][w].append(dict(change=c["before"] != c["after"], ok=a == x["gold"], abst=a == "undetermined",
                               ok_nc=(c["before"] if a == "undetermined" else a) == x["gold"],
                               cur=bool(cu) and str(cu[0]["a"]).strip().lower() == cu[0]["gold"]))
    return rows


def stats(rs):
    ch = [r for r in rs if r["change"]]
    sm = [r for r in rs if not r["change"]]
    if not ch or not sm:
        return None
    f = lambda key: (np.mean([r[key] for r in ch]) + np.mean([r[key] for r in sm])) / 2
    wr = [not r["ok"] and not r["abst"] for r in rs]
    return dict(bal=100 * f("ok"), bal_nc=100 * f("ok_nc"), cur=100 * np.mean([r["cur"] for r in rs]),
                abst=100 * np.mean([r["abst"] for r in rs]), wrong=100 * np.mean(wr), n=len(rs))


def complete(R, d):
    return {w for w, v in R[d].items() if len(v) == len(W[w]["cf"])}


def arms(R, ws_filter=None):
    out = {}
    for d in ARMS:
        ws = sorted(complete(R, d) if ws_filter is None else complete(R, d) & ws_filter)
        if len(ws) < 3:
            continue
        s = stats([r for w in ws for r in R[d][w]])
        out[d] = {k: round(float(v), 1) for k, v in s.items()} | {"worlds": len(ws)}
    return out


def pairs(R, rng, mem=MEM):
    P = []
    for i, a in enumerate(mem):
        for b in mem[i + 1:]:
            ws = sorted(complete(R, a) & complete(R, b))
            if len(ws) < 5:
                continue
            d = lambda s, key: stats([r for w in s for r in R[a][w]])[key] - stats([r for w in s for r in R[b][w]])[key]
            BS = [rng.choices(ws, k=len(ws)) for _ in range(B)]
            x = dict(a=a, b=b, worlds=len(ws), dcur=d(ws, "cur"), dbal=d(ws, "bal"), dnc=d(ws, "bal_nc"), ci={})
            for key in ("cur", "bal", "bal_nc"):
                v = []
                for s in BS:
                    try:
                        v.append(d(s, key))
                    except TypeError:
                        pass
                x["ci"][key] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            P.append(x)
    return P


def table(P, k, dk):
    inz = lambda c: c[0] <= 0 <= c[1]
    r = dict(both=0, cur=0, prb=0, none=0, rev=0)
    for x in P:
        c, p = not inz(x["ci"]["cur"]), not inz(x["ci"][k])
        r["both" if c and p else "cur" if c else "prb" if p else "none"] += 1
        if c and p and (x["dcur"] > 0) != (x[dk] > 0):
            r["rev"] += 1
    r["dis"] = r["cur"] + r["prb"] + r["rev"]
    r["n"] = len(P)
    tie = [x for x in P if inz(x["ci"]["cur"])]
    r["tied"] = len(tie)
    r["tied_sep"] = sum(1 for x in tie if not inz(x["ci"][k]))
    r["tied_sep_median"] = float(np.median([abs(x[dk]) for x in tie if not inz(x["ci"][k])])) if r["tied_sep"] else None
    return r


out = {}
rng = random.Random(21)

# ---------------------------------------------------------------- D. Mistral on the main study
dD = None
for c in ("memexp-d/x/ts", "memexp-d/ts"):
    if os.path.isdir(os.path.join(KO, c)):
        dD = os.path.join(KO, c)
if dD:
    R = load(dD, MI)
    PM = pairs(R, rng)
    out["mistral"] = dict(arms=arms(R), pairs=PM, table_bal=table(PM, "bal", "dbal"), table_nc=table(PM, "bal_nc", "dnc"))
    # duplicate / objection / new-observation probes (probes2), same scoring as gen_p2.py
    p2 = os.path.join(dD, "probes2", MI.replace("/", "_") + ".jsonl")
    if os.path.exists(p2):
        C = collections.defaultdict(lambda: collections.defaultdict(list))
        for l in open(p2, encoding="utf8"):
            x = json.loads(l)
            kk = x["k"].split("|")
            d, kind = kk[1], kk[-1]
            a = str(x["a"]).strip().lower()
            C[d][kind].append((a == x["gold"], a == "undetermined", a not in (x.get("before"), "undetermined")))
        out["mistral"]["probes2"] = {d: {kind: dict(n=len(v), ok=round(100 * np.mean([o for o, _, _ in v]), 1),
                                                     und=round(100 * np.mean([u for _, u, _ in v]), 1),
                                                     moved=round(100 * np.mean([mv for _, _, mv in v]), 1))
                                         for kind, v in K.items()} for d, K in C.items()}

# ---------------------------------------------------------------- E. long histories, all four models
dE = None
for c in ("memexp-e/x/ts_long", "memexp-e/ts_long"):
    if os.path.isdir(os.path.join(KO, c)):
        dE = os.path.join(KO, c)
if dE:
    out["long"] = {}
    for nm, m in PANEL.items():
        base = dE
        for c in ("memexp-f/x/ts_long", "memexp-e/x/ts_long"):  # MiniMax finished in kernel F
            if os.path.exists(os.path.join(KO, c, "perprobe", m.replace("/", "_") + ".jsonl")):
                base = os.path.join(KO, c)
                break
        R = load(base, m)
        if not R:
            continue
        mem6 = ["full", "rag", "summary", "facts", "ledger"]
        PL = pairs(R, rng, mem6)
        out["long"][nm] = dict(arms=arms(R), pairs=PL, table_bal=table(PL, "bal", "dbal") if PL else None,
                               table_nc=table(PL, "bal_nc", "dnc") if PL else None)

json.dump(out, open(os.path.join(HERE, "results", "lastexp.json"), "w"), indent=1)
for k, v in out.items():
    if k == "mistral":
        print("MISTRAL arms", {d: (s["cur"], s["bal"], s["worlds"]) for d, s in v["arms"].items()})
        print("MISTRAL pairs bal", v["table_bal"], "nc", v["table_nc"])
        print("MISTRAL probes2", v.get("probes2"))
    else:
        for nm, s in v.items():
            print("LONG", nm, {d: (a["cur"], a["bal"], a["worlds"]) for d, a in s["arms"].items()})
            print("LONG", nm, "pairs", s["table_bal"])
