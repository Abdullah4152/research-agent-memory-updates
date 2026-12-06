"""Stronger retrieval baseline: BM25 top-K sessions (default K=10 of 20), same one-probe-per-call probes as perprobe.py.
python ragk.py MODEL KEYS  (env K) -> ragk/<K>/<model>.jsonl"""
import sys, os, json, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, bm25
import final_score as F

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
K = int(os.environ.get("K", "10"))
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("ragk/%d" % K, exist_ok=True)
out = "ragk/%d/%s.jsonl" % (K, model.replace("/", "_"))
done = set()
if os.path.exists(out):
    done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")}
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])


def ask(w, q):
    c = "RETRIEVED SESSIONS:\n" + "\n\n".join(bm25(q, w["sessions"], k=K))
    p = "\n\n".join([POLICY, header(w), c, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    o = cl.chat(p, 6000, 4)
    if js(o) is None:
        o = cl.chat(p, 24000, 2)
    return str((js(o) or {}).get("status", "EMPTY")).strip().lower()


T, seen = [], set()
for wid in sorted(F.used[model]):
    w = W[wid]
    for i, c in enumerate(w["cf"]):
        T.append(("%s|rag%d|%d|cf" % (wid, K, i), w, "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"]))
        if (wid, c["cell"]) not in seen:
            seen.add((wid, c["cell"]))
            T.append(("%s|rag%d|%d|cur" % (wid, K, i), w, "What is the current status of %s?" % c["cell"], c["before"]))
T = [t for t in T if t[0] not in done]
print(model, "K", K, "todo", len(T), flush=True)


def one(t):
    k, w, q, gold = t
    try:
        a = ask(w, q)
    except Infra:
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, q=q, gold=gold, a=a)) + "\n")


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
    list(ex.map(one, T))
print(model, "pass finished", flush=True)
