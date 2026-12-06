"""Cross writer and reader: one model reads the STORED fact list (or ledger) that another model wrote, with the same one-probe-per-call
counterfactual and current-status probes as perprobe.py. Separates writing from reading.  python crossread.py READER WRITER KEYS
-> crossread/<reader>__<writer>.jsonl"""
import sys, os, json, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, ctx
import final_score as F
import score as S

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
reader, writer, keyf = sys.argv[1], sys.argv[2], sys.argv[3]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("crossread", exist_ok=True)
out = "crossread/%s__%s.jsonl" % (reader.replace("/", "_"), writer.replace("/", "_"))
done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(reader, [l.strip() for l in open(keyf) if l.strip()])
mem = {(r["world"], r["design"]): (r["mems"][-1] if r["mems"] else "") for r in S.R if r["model"] == writer}
DES = os.environ.get("DES", "facts").split(",")


def ask(w, d, q):
    c = ctx(d, w, len(w["sessions"]), mem[w["id"], d], q)
    p = "\n\n".join([POLICY, header(w), c, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    o = cl.chat(p, 6000, 4)
    if js(o) is None:
        o = cl.chat(p, 24000, 2)
    return str((js(o) or {}).get("status", "EMPTY")).strip().lower()


T, seen = [], set()
for wid in sorted(set(F.used[reader]) & set(F.used[writer])):
    w = W[wid]
    for d in DES:
        if (wid, d) not in mem:
            continue
        for i, c in enumerate(w["cf"]):
            T.append(("%s|%s|%d|cf" % (wid, d, i), w, d, "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"]))
            q = "What is the current status of %s?" % c["cell"]
            if (wid, d, q) not in seen:
                seen.add((wid, d, q))
                T.append(("%s|%s|%d|cur" % (wid, d, i), w, d, q, c["before"]))
T = [t for t in T if t[0] not in done]
print(reader, "reads", writer, "todo", len(T), flush=True)


def one(t):
    k, w, d, q, gold = t
    try:
        a = ask(w, d, q)
    except Infra:
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, q=q, gold=gold, a=a)) + "\n")


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
    list(ex.map(one, T))
print(reader, "reads", writer, "pass finished", flush=True)
