"""Panel results: every arm x every panel model, one probe per call. Reads perprobe/ (six designs + oracle + none) and systems/
(Mem0, Zep/Graphiti, Letta, policy-agnostic notes). Balanced accuracy with abstention scored wrong (bal) and as 'no change' (bal_nc);
95% world-clustered bootstrap. Only worlds that every panel model completed for an arm are used, so models are compared on identical
worlds. Writes results/panel.json."""
import json, os, random, collections, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PANEL = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
PANEL = os.environ["PANEL"].split(",") if os.environ.get("PANEL") else PANEL
ARMS = ["full", "rag", "summary", "facts", "verdict", "ledger", "mem0", "zep", "letta", "notes", "oracle", "none"]
W = {w["id"]: w for w in json.load(open(os.path.join(HERE, "data", "worlds.json")))}


def load(m):
    A = {}
    for sub, suf in (("perprobe", ".jsonl"), ("systems", ".probes.jsonl")):
        f = os.path.join(HERE, sub, m.replace("/", "_") + suf)
        if os.path.exists(f):
            for l in open(f, encoding="utf8"):
                x = json.loads(l); A[x["k"]] = x
    rows = collections.defaultdict(lambda: collections.defaultdict(list))  # arm -> world -> rows
    for k, x in A.items():
        w, d, i, kind = k.split("|")
        if kind != "cf":
            continue
        c = W[w]["cf"][int(i)]
        cu = [y for kk, y in A.items() if kk.startswith("%s|%s|" % (w, d)) and kk.endswith("|cur") and y["q"].endswith(c["cell"] + "?")]
        a = x["a"]
        rows[d][w].append(dict(change=c["before"] != c["after"], ok=a == x["gold"], abst=a == "undetermined",
                               ok_nc=(c["before"] if a == "undetermined" else a) == x["gold"],
                               cur=bool(cu) and cu[0]["a"] == cu[0]["gold"]))
    return rows


def stats(rs):
    ch = [r for r in rs if r["change"]]; sm = [r for r in rs if not r["change"]]
    if not ch or not sm:
        return None
    f = lambda key: (np.mean([r[key] for r in ch]) + np.mean([r[key] for r in sm])) / 2
    return dict(bal=f("ok"), bal_nc=f("ok_nc"), cur=np.mean([r["cur"] for r in rs]), abst=np.mean([r["abst"] for r in rs]),
                change=np.mean([r["ok"] for r in ch]), same=np.mean([r["ok"] for r in sm]), n=len(rs))


R = {m: load(m) for m in PANEL}
out = {}
rng = random.Random(0)
for d in ARMS:
    common = None
    for m in PANEL:
        ws = {w for w, v in R[m][d].items() if len(v) == len(W[w]["cf"])}
        common = ws if common is None else common & ws
    common = sorted(common or [])
    out[d] = {"worlds": len(common)}
    if not common:
        continue
    for m in PANEL:
        s = stats([r for w in common for r in R[m][d][w]])
        bs = [stats([r for w in rng.choices(common, k=len(common)) for r in R[m][d][w]]) for _ in range(1000)]
        bs = [b for b in bs if b]
        s = {k: (round(100 * float(v), 1) if k != "n" else v) for k, v in s.items()}
        for key in ("bal", "bal_nc"):
            s[key + "_ci"] = [round(100 * float(np.percentile([b[key] for b in bs], p)), 1) for p in (2.5, 97.5)]
        out[d][m] = s
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "panel.json"), "w"), indent=1)
for d in ARMS:
    print("%-8s worlds=%2d  " % (d, out[d]["worlds"]) + "  |  ".join(
        "%s cur %5.1f bal %5.1f %s nc %5.1f abst %5.1f" % (m.split("/")[1][:14], s["cur"], s["bal"], s["bal_ci"], s["bal_nc"], s["abst"])
        for m, s in out[d].items() if m != "worlds"))
