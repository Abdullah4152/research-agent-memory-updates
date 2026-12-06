"""Post hoc (round 9): two more neutral write prompts, nothing about sources. VARIANT=notebook|core.
Derived from factsrc.py: Same model, same worlds, FACTS rewritten with one added sentence asking
for source ids; then the same one-probe-per-call probes. python factsrc.py MODEL KEYS"""
import sys, os, json, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, CAP, WRITE
import final_score as F

VARIANTS = {"notebook": "You keep the research notebook for this project. Update the notebook with what this session adds, so that a colleague can pick up the work from the notebook alone.",
            "core": "Update your core memory: keep what is most important to remember about this project for future conversations, and remove what is outdated."}
VAR = os.environ["VARIANT"]
PROMPT = VARIANTS[VAR]
_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("prompts3/" + VAR, exist_ok=True)
_ms = model.replace("/", "_")
memf, out = "prompts3/%s/%s.mem.jsonl" % (VAR, _ms), "prompts3/%s/%s.probes.jsonl" % (VAR, _ms)
mems = {json.loads(l)["world"]: json.loads(l) for l in open(memf, encoding="utf-8")} if os.path.exists(memf) else {}
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])


def write(wid):
    if wid in mems:
        return
    w, mem, errs = W[wid], "", 0
    try:
        for s in w["sessions"]:
            o = cl.chat("\n\n".join([POLICY, header(w), "CURRENT MEMORY:\n" + (mem or "(empty)"), "NEW SESSION:\n" + s,
                                     "TASK:\n" + PROMPT + " Stay under %d characters." % CAP]), 24000, 4)
            if o.startswith("__ERROR__"):
                errs += 1
            else:
                mem = o[:CAP]
    except Infra:
        return
    with LOCK:
        open(memf, "a", encoding="utf-8").write(json.dumps(dict(world=wid, mem=mem, errs=errs)) + "\n")
        mems[wid] = dict(world=wid, mem=mem, errs=errs)


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "6"))) as ex:
    list(ex.map(write, sorted(F.used[model])))
done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
T = []
for wid, m in mems.items():
    w = W[wid]
    for i, c in enumerate(w["cf"]):
        for kind, q, g in (("cf", "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"]),
                           ("cur", "What is the current status of %s?" % c["cell"], c["before"])):
            k = "%s|%d|%s" % (wid, i, kind)
            if k not in done:
                T.append((k, w, m["mem"], q, g, c["before"]))


def one(t):
    k, w, mem, q, g, before = t
    p = "\n\n".join([POLICY, header(w), "MEMORY:\n" + mem, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    try:
        o = cl.chat(p, 6000, 4)
        if js(o) is None:
            o = cl.chat(p, 24000, 2)
    except Infra:
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, gold=g, before=before, a=str((js(o) or {}).get("status", "EMPTY")).lower())) + "\n")


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
    list(ex.map(one, T))
R = [json.loads(l) for l in open(out, encoding="utf-8")]
cfr = [r for r in R if r["k"].endswith("cf")]
ch = [r["a"] == r["gold"] for r in cfr if r["before"] != r["gold"]]
sm = [r["a"] == r["gold"] for r in cfr if r["before"] == r["gold"]]
m = lambda v: round(100 * sum(v) / len(v), 1) if v else None
print("worlds", len(mems), "write errs", sum(x["errs"] for x in mems.values()), "n_cf", len(cfr), "bal", (m(ch) + m(sm)) / 2 if ch and sm else None,
      "abst", m([r["a"] == "undetermined" for r in cfr]), "cur", m([r["a"] == r["gold"] for r in R if r["k"].endswith("cur")]), flush=True)
