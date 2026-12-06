"""Secondary arms for every panel model, on worlds that every panel model finished for that arm.
degrade (controlled ledger losses, with the ideal reader), policy2 (majority policy), probes2 (duplicates, objections,
new observations), factsrc (fact list that keeps source ids), longctx (padded transcript).
Balanced accuracy = mean of accuracy on status-changing and status-preserving probes; 'undetermined' counts as wrong
(bal) or as no change (nc). Writes results/aux_panel.json."""
import json, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PANEL = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
PANEL = os.environ["PANEL"].split(",") if os.environ.get("PANEL") else PANEL
W = {w["id"]: w for w in json.load(open(os.path.join(HERE, "data", "worlds.json")))}


def rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf8")]


def bal(rs, key="a"):
    ch = [r for r in rs if r["before"] != r["gold"]]; sm = [r for r in rs if r["before"] == r["gold"]]
    acc = lambda xs, nc: np.mean([((r["before"] if nc and r[key] == "undetermined" else r[key]) == r["gold"]) for r in xs])
    pct = lambda x: round(100.0 * float(x), 1)
    out = dict(n=len(rs), abst=pct(np.mean([r[key] == "undetermined" for r in rs])))
    if ch and sm:
        out["bal"] = pct((acc(ch, False) + acc(sm, False)) / 2)
        out["nc"] = pct((acc(ch, True) + acc(sm, True)) / 2)
    else:
        out["acc"] = pct(acc(rs, False))
    return out


def arm_table(load, group):
    """load(model) -> list of records with world; group(record) -> arm name. Common worlds per arm across the panel."""
    per = {m: collections.defaultdict(lambda: collections.defaultdict(list)) for m in PANEL}
    for m in PANEL:
        for r in load(m):
            per[m][group(r)][r["world"]].append(r)
    res = {}
    for arm in sorted(set(a for m in PANEL for a in per[m])):
        common = set.intersection(*[set(per[m][arm]) for m in PANEL]) if all(arm in per[m] for m in PANEL) else set()
        res[arm] = {"worlds": len(common)}
        for m in PANEL:
            if common:
                res[arm][m] = bal([r for w in sorted(common) for r in per[m][arm][w]])
    return res


def ms(m):
    return m.replace("/", "_")


def keyed(path):
    out = []
    for r in rows(path):
        p = r["k"].split("|")
        r["world"] = p[0]; r["parts"] = p
        out.append(r)
    return out


def longctx(m, pad):
    out = []
    for r in keyed(os.path.join(HERE, "longctx", "%s_pad%d.jsonl" % (ms(m), pad))):
        w, i, kind = r["parts"]
        r["before"] = W[w]["cf"][int(i)]["before"] if kind == "cf" else r["gold"]
        r["kind"] = kind
        out.append(r)
    return out


def factsrc(m):
    out = []
    for r in keyed(os.path.join(HERE, "factsrc", "%s.probes.jsonl" % ms(m))):
        r["kind"] = r["parts"][2]
        out.append(r)
    return out


R = {
    "degrade": arm_table(lambda m: keyed(os.path.join(HERE, "degrade", ms(m) + ".jsonl")), lambda r: r["parts"][1]),
    "degrade_ideal": arm_table(lambda m: [dict(r, a=r["ideal"]) for r in keyed(os.path.join(HERE, "degrade", ms(m) + ".jsonl"))],
                               lambda r: r["parts"][1]),
    "policy2": arm_table(lambda m: keyed(os.path.join(HERE, "policy2", ms(m) + ".jsonl")), lambda r: r["parts"][1]),
    "probes2": arm_table(lambda m: keyed(os.path.join(HERE, "probes2", ms(m) + ".jsonl")), lambda r: r["parts"][1] + "|" + r["parts"][3]),
    "factsrc": arm_table(factsrc, lambda r: r["kind"]),
    "longctx360": arm_table(lambda m: longctx(m, 360), lambda r: r["kind"]),
}
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(R, open(os.path.join(HERE, "results", os.environ.get("AUXOUT", "aux_panel.json")), "w"), indent=1)
for name, tab in R.items():
    print("==", name)
    for arm, v in tab.items():
        print("  %-22s worlds=%2d  " % (arm, v["worlds"]) + "  |  ".join(
            "%s %s" % (m.split("/")[1][:12], {k: x for k, x in s.items() if k != "n"}) for m, s in v.items() if m != "worlds"))
