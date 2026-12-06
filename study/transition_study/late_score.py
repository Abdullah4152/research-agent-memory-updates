"""Score the late arms on the panel worlds: realized updates (realized/), source-keeping fact prompt (factsrc/), deployed-system
re-implementations (systems/). Balanced accuracy = mean of accuracy on status-changing and status-preserving probes; 'undetermined'
counts as wrong; also abstention and confidently-wrong shares, and world counts. -> results/late.json"""
import json, os, collections

HERE = os.path.dirname(os.path.abspath(__file__))
W = {w["id"]: w for w in json.load(open(os.path.join(HERE, "data", "worlds.json")))}
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]


def key(wid, arm, i, suffix):
    return "%s|%d|%s" % (wid, i, suffix) if arm == "facts_src" else "%s|%s|%d|%s" % (wid, arm, i, suffix)


def load(path):
    rows = {}
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            rows.setdefault(r["k"], r)
    return rows


def score(rows, arm, suffix, worlds):
    c = collections.Counter()
    for wid in worlds:
        for i, p in enumerate(W[wid]["cf"]):
            r = rows.get(key(wid, arm, i, suffix))
            if r is None:
                return None
            ch = "chg" if p["before"] != p["after"] else "same"
            o = "abst" if r["a"] == "undetermined" else ("ok" if r["a"] == p["after"] else "wrong")
            c[(ch, o)] += 1
    acc = lambda ch: 100.0 * c[(ch, "ok")] / max(1, sum(v for (k, _), v in c.items() if k == ch))
    n = sum(c.values())
    # current status of each probed cell, from any current-status row of the same cell
    cell = {}
    for k, r in rows.items():
        if k.endswith("|cur"):
            p = k.split("|")
            i = int(p[-2])
            if p[0] in W and i < len(W[p[0]]["cf"]) and (arm == "facts_src" or p[1] == arm):
                cell.setdefault((p[0], W[p[0]]["cf"][i]["cell"]), r["a"])
    cur = [cell.get((wid, p["cell"])) == p["before"] for wid in worlds for p in W[wid]["cf"] if (wid, p["cell"]) in cell]
    return dict(cur=round(100.0 * sum(cur) / len(cur), 1) if cur else None, bal=round((acc("chg") + acc("same")) / 2, 1), abst=round(100.0 * sum(v for (_, o), v in c.items() if o == "abst") / n, 1),
                wrong=round(100.0 * sum(v for (_, o), v in c.items() if o == "wrong") / n, 1), n=n)


def complete(rows, arm, suffix):
    return [wid for wid in sorted(W) if all(key(wid, arm, i, suffix) in rows for i in range(len(W[wid]["cf"])))]


out = {}
SRC = {"realized": ("realized/%s.jsonl", "real", ["full", "rag", "summary", "facts", "verdict", "ledger"]),
       "factsrc": ("factsrc/%s.probes.jsonl", "cf", ["facts_src"]),
       "systems": ("systems/%s.probes.jsonl", "cf", ["mem0", "zep", "letta", "notes"])}
for name, (pat, suf, arms) in SRC.items():
    R = {m: load(os.path.join(HERE, pat % m.replace("/", "_"))) for m in M}
    for a in arms:
        common = set(W)
        for m in M:
            common &= set(complete(R[m], a, suf))
        res = {"worlds": len(common), "per_model_worlds": {m: len(complete(R[m], a, suf)) for m in M}}
        for m in M:
            ws = complete(R[m], a, suf)
            res[m] = score(R[m], a, suf, sorted(common)) if common else (score(R[m], a, suf, ws) if ws else None)
        out["%s:%s" % (name, a)] = res
json.dump(out, open(os.path.join(HERE, "results", "late.json"), "w"), indent=1)
for k, v in out.items():
    print("%-18s W=%-2d %s | %s" % (k, v["worlds"], v["per_model_worlds"].values(),
          " | ".join("%s" % ("-" if v[m] is None else "bal %.1f abst %.1f wr %.1f" % (v[m]["bal"], v[m]["abst"], v[m]["wrong"])) for m in M)))
