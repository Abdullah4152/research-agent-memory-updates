"""Which worlds each arm covers, per panel model."""
import json, os, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__))
PANEL = ["nvidia_nemotron-3.5-super-vl-120b-a12b", "nvidia_nemotron-3-ultra-550b-a55b", "minimaxai_minimax-m3.1-flash"]


def worlds_of(f, key="k"):
    c = collections.Counter()
    if not os.path.exists(f):
        return c
    for l in open(f, encoding="utf8"):
        x = json.loads(l)
        w = x.get("world") or str(x.get(key, "")).split("|")[0]
        c[w] += 1
    return c


for m in PANEL:
    print("==", m)
    raw = collections.defaultdict(set)
    if os.path.exists(f"raw/{m}.jsonl"):
        for l in open(f"raw/{m}.jsonl", encoding="utf8"):
            r = json.loads(l); raw[r["world"]].add(r["design"])
    print("  raw complete worlds:", sum(len(v) == 6 for v in raw.values()))
    for sub in ["perprobe", "oracle", "degrade", "policy2", "factsrc", "probes2", "longctx", "systems"]:
        fs = sorted(glob.glob(f"{sub}/{m}*.jsonl"))
        for f in fs:
            c = worlds_of(f)
            print("  %-60s worlds=%2d lines=%d" % (f, len(c), sum(c.values())))
