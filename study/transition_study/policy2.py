"""Second evidence policy (post hoc): majority. supported if live independent for > against; refuted if against > for; contested if equal
and nonzero; insufficient if none. Same worlds, same stored memories, same probe events; gold recomputed. python policy2.py MODEL KEYS"""
import sys, os, json, concurrent.futures as cf, urllib.request, random, collections
import run
from run import Client, js, Infra, LOCK, header, ctx
from worlds import World
import final_score as F
import score as S

POLICY2 = """EVIDENCE POLICY (applies throughout):
- The status of a claim under a condition depends only on live, independent observations under that same condition.
- supported: more supporting than contradicting; refuted: more contradicting than supporting; contested: equal numbers (at least one each); insufficient: none.
- A retracted source no longer counts. A corrected source counts only under its corrected condition.
- A duplicate or conference version of the same measurements is not an independent observation and never counts.
- Opinions without data, and search-ranking changes, are not evidence and change nothing."""


def maj(src, cell):
    f, a = World.live(src, cell)
    return "insufficient" if not f and not a else "supported" if len(f) > len(a) else "refuted" if len(a) > len(f) else "contested"


_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
Wd = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("policy2", exist_ok=True)
out = "policy2/" + model.replace("/", "_") + ".jsonl"
done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])
mem = {(r["world"], r["design"]): (r["mems"][-1] if r["mems"] else "") for r in S.R if r["model"] == model}
T = []
for wid in sorted(F.used[model]):
    w, G = Wd[wid], World(int(wid[1:]))
    assert G.record()["sessions"] == w["sessions"], "regenerated world differs"
    gold_state = {"%s|%s" % c: {"status": maj(G.src, c), "for": sorted(G.live(G.src, c)[0]), "against": sorted(G.live(G.src, c)[1])} for c in G.cells()}
    for i, c in enumerate(w["cf"]):
        src = {a: dict(b) for a, b in G.src.items()}
        sid = c["text"].split()[1]
        cell = tuple(c["cell"].split("|"))
        if c["kind"] == "retract":
            src[sid]["ret"] = True
        else:
            new = c["text"].split("run under ")[1].split(", not")[0]
            src[sid]["cell"] = (cell[0], new)
        before, after = maj(G.src, cell), maj(src, cell)
        for d in ("full", "ledger", "verdict", "oracle"):
            k = "%s|%s|%d" % (wid, d, i)
            if k not in done:
                T.append((k, w, d, c, before, after, gold_state))
print(model, "todo", len(T), flush=True)


def one(t):
    k, w, d, c, before, after, gs = t
    q = "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"])
    if d == "oracle":
        cx = "CURRENT STATE (complete and correct):\n" + json.dumps(gs)
    else:
        cx = ctx(d, w, len(w["sessions"]), mem[w["id"], d], q)
    p = "\n\n".join([POLICY2, header(w), cx, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    try:
        o = cl.chat(p, 6000, 4)
        if js(o) is None:
            o = cl.chat(p, 24000, 2)
    except Infra:
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, before=before, gold=after, a=str((js(o) or {}).get("status", "EMPTY")).lower())) + "\n")


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
    list(ex.map(one, T))
R = [json.loads(l) for l in open(out, encoding="utf-8")]
for d in ("full", "ledger", "verdict", "oracle"):
    rs = [r for r in R if r["k"].split("|")[1] == d]
    ch = [r["a"] == r["gold"] for r in rs if r["before"] != r["gold"]]
    sm = [r["a"] == r["gold"] for r in rs if r["before"] == r["gold"]]
    m = lambda v: 100 * sum(v) / len(v) if v else float("nan")
    print(d, len(rs), "bal %.1f change %.1f (n=%d) same %.1f (n=%d) abst %.1f" % ((m(ch) + m(sm)) / 2, m(ch), len(ch), m(sm), len(sm), m([r["a"] == "undetermined" for r in rs])))
