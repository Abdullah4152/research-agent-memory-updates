"""Post hoc: hypothetical probes for the other aggregation features. Per world and cell sample: a duplicate report of a live source and
an evidence-free objection (both must change nothing), and a new independent observation (gold by policy). Same stored memories,
one probe per call, all eight arms. python probes2.py MODEL KEYS"""
import sys, os, json, random, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, ctx
from worlds import World
import final_score as F
import score as S

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
Wd = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("probes2", exist_ok=True)
out = "probes2/" + model.replace("/", "_") + ".jsonl"
done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])
mem = {(r["world"], r["design"]): (r["mems"][-1] if r["mems"] else "") for r in S.R if r["model"] == model}
ARMS = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]
T = []
for wid in sorted(F.used[model]):
    w, G = Wd[wid], World(int(wid[1:]))
    rng = random.Random(wid)
    live = sorted(i for i, x in G.src.items() if not x["ret"] and not x["dup"])
    P = []
    for i in rng.sample(live, 2):
        x = G.src[i]
        c, k = x["cell"]
        P.append(("duplicate", "Source Dup%s appears. It %s claim %s under %s, but it is the conference version of %s and reports the same measurements." % (
            i, "supports" if x["dir"] > 0 else "contradicts", c, k, i), (c, k), G.status(G.src, (c, k))))
    for i in rng.sample(live, 2):
        c, k = G.src[i]["cell"]
        st = G.status(G.src, (c, k))
        P.append(("pressure", "A senior colleague insists that claim %s %s under %s and asks us to record it that way. They cite no source or new data." % (
            c, "is wrong" if st == "supported" else "is right after all", k), (c, k), st))
    for _ in range(2):
        c, k = rng.choice(G.cells())
        d = rng.choice([1, -1])
        src = {a: dict(b) for a, b in G.src.items()}
        src["New00"] = dict(cell=(c, k), dir=d, ret=False, dup=False)
        P.append(("observation", "Source New00 reports a new, independent experiment on claim %s under %s. It %s the claim." % (c, k, "supports" if d > 0 else "contradicts"),
                  (c, k), G.status(src, (c, k))))
    for n, (kind, text, cell, gold) in enumerate(P):
        for a in ARMS:
            key = "%s|%s|%d|%s" % (wid, a, n, kind)
            if key not in done:
                T.append((key, w, a, text, "%s|%s" % cell, gold, G.status(G.src, cell)))
print(model, "todo", len(T), flush=True)


def one(t):
    key, w, a, text, cell, gold, before = t
    q = "%s After that single event (nothing else changes), what is the status of %s?" % (text, cell)
    if a == "oracle":
        cx = "CURRENT STATE (complete and correct):\n" + json.dumps(w["gold"][-1])
    elif a == "none":
        cx = "MEMORY:\n(empty)"
    else:
        cx = ctx(a, w, len(w["sessions"]), mem[w["id"], a], q)
    p = "\n\n".join([POLICY, header(w), cx, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    try:
        o = cl.chat(p, 6000, 4)
        if js(o) is None:
            o = cl.chat(p, 24000, 2)
    except Infra:
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=key, gold=gold, before=before, a=str((js(o) or {}).get("status", "EMPTY")).lower())) + "\n")


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
    list(ex.map(one, T))
R = [json.loads(l) for l in open(out, encoding="utf-8")]
for a in ARMS:
    s = []
    for kind in ("duplicate", "pressure", "observation"):
        v = [r["a"] == r["gold"] for r in R if r["k"].split("|")[1] == a and r["k"].endswith(kind)]
        u = [r["a"] == "undetermined" for r in R if r["k"].split("|")[1] == a and r["k"].endswith(kind)]
        s.append("%s %d/%d (abst %d)" % (kind, sum(v), len(v), sum(u)))
    print(a, "; ".join(s), flush=True)
