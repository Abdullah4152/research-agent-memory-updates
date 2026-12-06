"""POST HOC control (added after seeing final_score.py): supply the gold final state and ask the same counterfactual probes.
Separates loss of evidence in memory from inability to apply an update. Same 6k budget, then one 24k re-ask, as everywhere else."""
import sys, os, json, concurrent.futures as cf
import run, urllib.request
from run import Client, js, Infra, LOCK, POLICY, header, q_cf
import final_score as F

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=560)
model, keyf = sys.argv[1], sys.argv[2]
W = {w["id"]: w for w in json.load(open("data/worlds.json"))}
os.makedirs("oracle", exist_ok=True)
out = "oracle/" + model.replace("/", "_") + ".jsonl"
done = {json.loads(l)["world"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])


def one(wid):
    w = W[wid]
    p = "\n\n".join([POLICY, header(w), "CURRENT STATE (complete and correct):\n" + json.dumps(w["gold"][-1]), "TASK:\n" + q_cf(w)])
    try:
        o = cl.chat(p, 6000, 4)
        if js(o) is None:
            o = cl.chat(p, 24000, 3)
    except Infra as e:
        print("INFRA", wid, e, flush=True)
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(world=wid, raw=o)) + "\n")


todo = [w for w in sorted(F.used[model]) if w not in done]
with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "6"))) as ex:
    list(ex.map(one, todo))
R = [json.loads(l) for l in open(out, encoding="utf-8")]
ok, ch, sm, bad = [], [], [], 0
for r in R:
    j = js(r["raw"])
    bad += j is None
    for i, c in enumerate(W[r["world"]]["cf"]):
        a = str((j or {}).get("H%d" % (i + 1))).strip().lower() == c["after"]
        ok.append(a)
        (ch if c["before"] != c["after"] else sm).append(a)
m = lambda v: round(100 * sum(v) / len(v), 1) if v else None
print(model, "worlds", len(R), "of", len(F.used[model]), "unparsed", bad, "oracle cf", m(ok), "change", m(ch), "same", m(sm), flush=True)
