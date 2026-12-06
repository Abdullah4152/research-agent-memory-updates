"""Matched realized-update arm (post hoc, requested in review). For every counterfactual probe of the one-probe study, the probed event
is realized instead of hypothesized: it arrives as session 21, written memories are rewritten with it by the same write prompt, and the
model is then asked the current status of the probed cell. Same worlds, same stored memories, same probes, same gold (the probe's
'after' status). Two calls per probe for written memories (write + ask), one for full/rag/oracle/none. python realized.py MODEL KEYS"""
import sys, os, json, copy, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, ctx, CAP, WRITE
import final_score as F
import score as S

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("realized", exist_ok=True)
out = "realized/" + model.replace("/", "_") + ".jsonl"
done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])
mem = {(r["world"], r["design"]): (r["mems"][-1] if r["mems"] else "") for r in S.R if r["model"] == model}
DES = ["full", "rag", "summary", "facts", "verdict", "ledger"]


def session21(text):
    return "### Session 21\n[s21_t1] Notice received today: " + text


def one(t):
    k, w, d, c = t
    s21 = session21(c["text"])
    w2 = copy.copy(w)
    w2["sessions"] = list(w["sessions"]) + [s21]
    q = "What is the current status of %s?" % c["cell"]
    m2 = ""
    try:
        if d in WRITE:
            o = cl.chat("\n\n".join([POLICY, header(w), "CURRENT MEMORY:\n" + (mem[w["id"], d] or "(empty)"), "NEW SESSION:\n" + s21,
                                     "TASK:\n" + WRITE[d] + " Stay under %d characters." % CAP]), 24000, 4)
            if o.startswith("__ERROR__"):
                return
            m2 = o[:CAP]
        p = "\n\n".join([POLICY, header(w), ctx(d, w2, len(w2["sessions"]), m2, q),
                         "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                         "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
        o = cl.chat(p, 6000, 4)
        if js(o) is None:
            o = cl.chat(p, 24000, 2)
    except Infra:
        return
    a = str((js(o) or {}).get("status", "EMPTY")).strip().lower()
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, gold=c["after"], before=c["before"], a=a, mem2=m2)) + "\n")


T = [("%s|%s|%d|real" % (wid, d, i), W[wid], d, c)
     for wid in sorted(F.used[model]) for d in DES for i, c in enumerate(W[wid]["cf"])]
T = [t for t in T if t[0] not in done]
print(model, "realized todo", len(T), flush=True)
with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
    list(ex.map(one, T))
print(model, "REALIZED DONE", flush=True)
