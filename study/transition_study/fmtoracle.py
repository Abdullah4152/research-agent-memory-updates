"""Post hoc (round 19): format-matched oracle. The true final state is rendered in the format of a written memory (prose summary,
fact list, ledger text) instead of structured JSON, then the same one-probe-per-call probes are asked. Separates what the memory
kept from what reading a free-text format costs.  FMT=prose|facts|ledger python fmtoracle.py MODEL KEYS -> fmtoracle/<fmt>/<model>.jsonl"""
import sys, os, json, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header
import final_score as F

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
model, keyf = sys.argv[1], sys.argv[2]
FMT = os.environ["FMT"]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
D = "fmtoracle/%s" % FMT
os.makedirs(D, exist_ok=True)
out = "%s/%s.jsonl" % (D, model.replace("/", "_"))
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])
_ls = lambda v: ", ".join(sorted(v)) if v else "none"


def render(w):
    st = w["gold"][-1]
    claims = w["claims"]
    if FMT == "ledger":
        return "\n".join("%s | %s | status: %s | live supporting: %s | live contradicting: %s" % (c.split("|")[0], c.split("|")[1], v["status"], _ls(v["for"]), _ls(v["against"]))
                         for c, v in sorted(st.items()))
    if FMT == "facts":
        L = []
        for c, v in sorted(st.items()):
            cid, cond = c.split("|")
            L.append("- Claim %s under %s is %s." % (cid, cond, v["status"]))
            L += ["- Source %s supports claim %s under %s." % (s, cid, cond) for s in sorted(v["for"])]
            L += ["- Source %s contradicts claim %s under %s." % (s, cid, cond) for s in sorted(v["against"])]
        return "\n".join(L)
    P = []
    for cid, (text, conds) in claims.items():
        parts = []
        for cond in conds:
            v = st.get("%s|%s" % (cid, cond))
            if v is None:
                continue
            s = "under %s it is %s" % (cond, v["status"])
            if v["for"]:
                s += ", supported by %s" % " and ".join(sorted(v["for"]))
            if v["against"]:
                s += "%s contradicted by %s" % (" and" if v["for"] else ",", " and ".join(sorted(v["against"])))
            parts.append(s)
        P.append("Claim %s (%s): %s." % (cid, text, "; ".join(parts)))
    return " ".join(P)


done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
T, seen = [], set()
for wid in sorted(F.used[model]):
    w = W[wid]
    mem = render(w)
    for i, c in enumerate(w["cf"]):
        T.append(("%s|%d|cf" % (wid, i), w, mem, "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"], c["before"]))
        if (wid, c["cell"]) not in seen:
            seen.add((wid, c["cell"]))
            T.append(("%s|%d|cur" % (wid, i), w, mem, "What is the current status of %s?" % c["cell"], c["before"], c["before"]))
T = [x for x in T if x[0] not in done]
print(model, FMT, "todo", len(T), flush=True)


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
print(model, FMT, "pass finished", flush=True)
