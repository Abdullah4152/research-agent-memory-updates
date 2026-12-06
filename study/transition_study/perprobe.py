"""One counterfactual probe per call, from the STORED memories (read side only; no memory is rewritten), with an explicit 'undetermined' option.
Removes the one-call-answers-16-probes failure mode and separates abstention from error. python perprobe.py MODEL KEYS
Arms: the six designs, plus 'oracle' (gold state) and 'none' (no memory). Adds a current-status probe so latent error is comparable."""
import sys, os, json, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, ctx, bm25, WRITE
import final_score as F
import score as S

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("perprobe", exist_ok=True)
out = "perprobe/" + model.replace("/", "_") + ".jsonl"
done = set()
if os.path.exists(out):
    done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")}
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])
mem = {(r["world"], r["design"]): (r["mems"][-1] if r["mems"] else "") for r in S.R if r["model"] == model}
DES = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]


def ask(w, d, q):
    if d == "oracle":
        c = "CURRENT STATE (complete and correct):\n" + json.dumps(w["gold"][-1])
    elif d == "none":
        c = "MEMORY:\n(empty)"
    else:
        c = ctx(d, w, len(w["sessions"]), mem[w["id"], d], q)
    p = "\n\n".join([POLICY, header(w), c, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    o = cl.chat(p, 6000, 4)
    if js(o) is None:
        o = cl.chat(p, 24000, 2)
    return str((js(o) or {}).get("status", "EMPTY")).strip().lower()


T = []
for wid in sorted(F.used[model]):
    w = W[wid]
    for d in DES:
        for i, c in enumerate(w["cf"]):
            T.append(("%s|%s|%d|cf" % (wid, d, i), w, d, "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"]))
            T.append(("%s|%s|%d|cur" % (wid, d, i), w, d, "What is the current status of %s?" % c["cell"], c["before"]))
T = [t for t in T if t[0] not in done]
# budget: current-status probes deduplicate per cell
seen, T2 = set(), []
for t in T:
    k = (t[1]["id"], t[2], t[3])
    if k in seen:
        continue
    seen.add(k)
    T2.append(t)
if os.environ.get("CF_ONLY"):  # retry transport failures without re-asking answered current-status cells
    T2 = [t for t in T2 if t[0].endswith("|cf")]
print(model, "todo", len(T2), flush=True)


def one(t):
    k, w, d, q, gold = t
    try:
        a = ask(w, d, q)
    except Infra as e:
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, q=q, gold=gold, a=a)) + "\n")


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
    list(ex.map(one, T2))
print(model, "pass finished", flush=True)
