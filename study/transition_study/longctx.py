"""Long-history stress (post hoc): same worlds and events, FULL design, sessions padded with additional neutral filler lines
(seeded, no evidence content). One probe per call, as in perprobe.py. python longctx.py MODEL KEYS PAD"""
import sys, os, json, random, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header
from worlds import FILL
import final_score as F

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=560)
model, keyf, pad = sys.argv[1], sys.argv[2], int(sys.argv[3])
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("longctx", exist_ok=True)
out = "longctx/%s_pad%d.jsonl" % (model.replace("/", "_"), pad)
done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])


def padded(w):
    r = random.Random(w["id"])
    S = []
    for s in w["sessions"]:
        head, *lines = s.split("\n")
        for _ in range(pad):
            lines.insert(r.randint(0, len(lines)), "[note] " + r.choice(FILL))
        S.append("\n".join([head] + lines))
    return "SESSION HISTORY:\n" + "\n\n".join(S)


T = []
for wid in sorted(F.used[model]):
    w = W[wid]
    H = padded(w)
    for i, c in enumerate(w["cf"]):
        for kind, q, g in (("cf", "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"]),
                           ("cur", "What is the current status of %s?" % c["cell"], c["before"])):
            k = "%s|%d|%s" % (wid, i, kind)
            if k not in done:
                T.append((k, w, H, q, g))
print(model, pad, "todo", len(T), "chars/history", len(T[0][2]) if T else 0, flush=True)


def one(t):
    k, w, H, q, g = t
    p = "\n\n".join([POLICY, header(w), H, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    try:
        o = cl.chat(p, 6000, 4)
        if js(o) is None:
            o = cl.chat(p, 24000, 2)
    except Infra:
        return
    a = str((js(o) or {}).get("status", "EMPTY")).strip().lower()
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, gold=g, a=a)) + "\n")


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
    list(ex.map(one, T))
R = [json.loads(l) for l in open(out, encoding="utf-8")]
cfw = [r for r in R if r["k"].endswith("cf")]
ch = [r["a"] == r["gold"] for r in cfw if W[r["k"].split("|")[0]]["cf"][int(r["k"].split("|")[1])]["before"] != r["gold"]]
sm = [r["a"] == r["gold"] for r in cfw if W[r["k"].split("|")[0]]["cf"][int(r["k"].split("|")[1])]["before"] == r["gold"]]
cu = [r["a"] == r["gold"] for r in R if r["k"].endswith("cur")]
m = lambda v: round(100 * sum(v) / len(v), 1) if v else None
print(model, "pad", pad, "n_cf", len(cfw), "bal", round((m(ch) + m(sm)) / 2, 1) if ch and sm else None, "change", m(ch), "same", m(sm),
      "abst", m([r["a"] == "undetermined" for r in cfw]), "cur", m(cu), flush=True)
