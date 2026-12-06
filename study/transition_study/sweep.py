"""Post hoc (round 19): prompt sweep over neutral write prompts, derived from capped.py.
Post hoc (round 17): a cap that binds. Same worlds, models and probes as the main study, but every written memory is capped at
CAP characters (default 1000 instead of 4000). VARIANT=notebook|summary|ledger. python capped.py MODEL KEYS -> capped/<CAP>/<variant>/"""
import sys, os, json, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, WRITE
import final_score as F

CAP = int(os.environ.get("CAP", "1000"))
VARIANTS = {"notebook": "You keep the research notebook for this project. Update the notebook with what this session adds, so that a colleague can pick up the work from the notebook alone.",
            "summary": WRITE["summary"], "ledger": WRITE["ledger"], "facts": WRITE["facts"],
            "core": "Update your core memory: keep what is most important to remember about this project for future conversations, and remove what is outdated.",
            "extract": "Extract the important facts from the new session and merge them into the memory: add new facts, update facts that changed, and delete facts that are contradicted. Output only the full updated memory.",
            "saved": "Update the saved memories: keep useful, lasting details about this project that would help in future conversations. Output only the saved memories.",
            "notesmd": "Update NOTES.md, the project notes file: record what was learned in this session so that work can resume later. Output only the full file.",
            "bullets": "Keep a running bullet-point log of the key findings. Add this session's findings and revise earlier bullets if needed. Output only the bullets."}
VAR = os.environ["VARIANT"]
PROMPT = VARIANTS[VAR]
_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
D = "sweep/%d/%s" % (CAP, VAR)
os.makedirs(D, exist_ok=True)
_ms = model.replace("/", "_")
memf, out = "%s/%s.mem.jsonl" % (D, _ms), "%s/%s.probes.jsonl" % (D, _ms)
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
T, seen = [], set()
for wid, m in mems.items():
    w = W[wid]
    for i, c in enumerate(w["cf"]):
        T.append(("%s|%d|cf" % (wid, i), w, m["mem"], "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"], c["before"]))
        if (wid, c["cell"]) not in seen:
            seen.add((wid, c["cell"]))
            T.append(("%s|%d|cur" % (wid, i), w, m["mem"], "What is the current status of %s?" % c["cell"], c["before"], c["before"]))
T = [x for x in T if x[0] not in done]
print(model, VAR, "worlds", len(mems), "todo", len(T), flush=True)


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


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
    list(ex.map(one, T))
print(model, VAR, "pass finished", flush=True)
