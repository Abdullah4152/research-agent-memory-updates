"""Graded sensitivity (post hoc): programmatic ledgers built from the true sources with ONE controlled loss each, read by the model on the
same probes. 'ideal' = what a perfect reader of that record would answer by applying the policy to the record. python degrade.py MODEL KEYS"""
import sys, os, json, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header
from worlds import World
import final_score as F

LOSSES = ["exact", "dups_counted", "retracted_kept", "conditions_merged", "one_source_per_side", "status_only"]


def record(G, loss):
    rows = {}
    for (c, k) in G.cells():
        f, a = [], []
        for i, x in G.src.items():
            same = tuple(x["cell"]) == (c, k) if loss != "conditions_merged" else x["cell"][0] == c
            live = not x["ret"] or loss == "retracted_kept"
            indep = not x["dup"] or loss == "dups_counted"
            if same and live and indep:
                (f if x["dir"] > 0 else a).append(i)
        f, a = sorted(f), sorted(a)
        if loss == "one_source_per_side":
            f, a = f[:1], a[:1]
        st = World.status({i: G.src[i] for i in G.src}, (c, k))
        key = "%s|%s" % (c, k) if loss != "conditions_merged" else "%s|all conditions" % c
        rows[key] = {"status": st} if loss == "status_only" else {"status": st if loss != "conditions_merged" else ("contested" if f and a else "supported" if f else "refuted" if a else "insufficient"),
                                                                 "for": f, "against": a}
    return rows


def ideal(rec, c, loss):
    """apply the probe event to the record itself with the policy; None if the record cannot determine it"""
    sid = c["text"].split()[1]
    cell = c["cell"] if loss != "conditions_merged" else c["cell"].split("|")[0] + "|all conditions"
    r = rec.get(cell)
    if r is None or "for" not in r:
        return None
    f, a = list(r["for"]), list(r["against"])
    if sid not in f + a:
        return None          # the record does not list the source, so the event's effect cannot be read off it
    if loss != "conditions_merged" or c["kind"] == "retract":
        f = [x for x in f if x != sid]
        a = [x for x in a if x != sid]
    return "contested" if f and a else "supported" if f else "refuted" if a else "insufficient"


if __name__ == "__main__":
    _o = urllib.request.urlopen
    run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
    model, keyf = sys.argv[1], sys.argv[2]
    Wd = {w["id"]: w for w in json.load(open("data/worlds.json"))}
    os.makedirs("degrade", exist_ok=True)
    out = "degrade/" + model.replace("/", "_") + ".jsonl"
    done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])
    T = []
    for wid in sorted(F.used[model]):
        w, G = Wd[wid], World(int(wid[1:]))
        assert G.record()["sessions"] == w["sessions"]
        for loss in LOSSES:
            rec = record(G, loss)
            for i, c in enumerate(w["cf"]):
                k = "%s|%s|%d" % (wid, loss, i)
                if k not in done:
                    T.append((k, w, rec, c, ideal(rec, c, loss)))
    print(model, "todo", len(T), flush=True)

    def one(t):
        k, w, rec, c, idl = t
        q = "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"])
        p = "\n\n".join([POLICY, header(w), "MEMORY (claim file):\n" + json.dumps(rec, indent=0), "TASK:\n" + q +
                         "\nIf the material above does not determine the answer, reply undetermined. "
                         "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
        try:
            o = cl.chat(p, 6000, 4)
            if js(o) is None:
                o = cl.chat(p, 24000, 2)
        except Infra:
            return
        with LOCK:
            open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, before=c["before"], gold=c["after"], ideal=idl,
                                                                   a=str((js(o) or {}).get("status", "EMPTY")).lower())) + "\n")

    with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
        list(ex.map(one, T))
    print("pass finished", flush=True)
