"""Score the one-probe-per-call arm. Balanced accuracy over change/preserve halves; abstention reported separately; latent error =
share of probes whose current status was answered correctly but whose counterfactual was wrong. Bootstrap over worlds."""
import json, glob, random, collections, os
import numpy as np
DES = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
out = {}
for f in sorted(glob.glob("perprobe/*.jsonl")):
    m = os.path.basename(f)[:-6]
    A = {}
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        A.setdefault((x["k"].split("|")[0], x["k"].split("|")[1], x["q"]), x)
    cur = {(w, d, x["q"]): x for (w, d, q), x in A.items() if x["k"].endswith("|cur")}
    rows = collections.defaultdict(list)          # (design) -> list of (world, change?, ok, abst, cur_ok)
    for (w, d, q), x in A.items():
        if not x["k"].endswith("|cf"):
            continue
        i = int(x["k"].split("|")[2])
        c = W[w]["cf"][i]
        cq = "What is the current status of %s?" % c["cell"]
        cu = cur.get((w, d, cq))
        rows[d].append((w, c["before"] != c["after"], x["a"] == x["gold"], x["a"] == "undetermined", cu is not None and cu["a"] == cu["gold"]))
    worlds = sorted({r[0] for v in rows.values() for r in v})
    rng = random.Random(0)

    def stats(rs):
        ch = [r[2] for r in rs if r[1]]
        sm = [r[2] for r in rs if not r[1]]
        lat = [not r[2] for r in rs if r[4]]
        return dict(bal=(np.mean(ch) + np.mean(sm)) / 2 if ch and sm else np.nan, change=np.mean(ch) if ch else np.nan,
                    same=np.mean(sm) if sm else np.nan, abst=np.mean([r[3] for r in rs]), cur=np.mean([r[4] for r in rs]),
                    latent=np.mean(lat) if lat else np.nan, n=len(rs))

    res = {}
    for d in DES:
        rs = rows.get(d, [])
        if not rs:
            continue
        s = stats(rs)
        bw = collections.defaultdict(list)
        for r in rs:
            bw[r[0]].append(r)
        bs = [stats([r for ww in rng.choices(worlds, k=len(worlds)) for r in bw[ww]])["bal"] for _ in range(1000)]
        s["bal_ci"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
        res[d] = {k: (round(100 * float(v), 1) if k not in ("n", "bal_ci") else v) for k, v in s.items()}
        res[d]["bal_ci"] = [round(100 * v, 1) for v in s["bal_ci"]]
    out[m] = res
    print(m, len(worlds), "worlds")
    for d, s in res.items():
        print("   %-8s n=%4d bal %5.1f %s change %5.1f same %5.1f abst %5.1f cur %5.1f latent %5.1f" % (d, s["n"], s["bal"], s["bal_ci"], s["change"], s["same"], s["abst"], s["cur"], s["latent"]))
json.dump(out, open("results/perprobe.json", "w"), indent=1)
