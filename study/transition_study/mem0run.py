"""Post hoc (round 19): a deployed memory product. The open-source Mem0 library (mem0ai) with its own extraction and update
prompts, driven by the same panel model through the NVIDIA OpenAI-compatible endpoint; local fastembed embeddings and an
on-disk Qdrant store. Each session is added as one user message; at probe time Mem0's top-k search results for the probe are
the memory. Same one-probe-per-call probes as everywhere else.  python mem0run.py MODEL KEYS [n_worlds] -> mem0lib/<model>.jsonl"""
import sys, os, json, random, threading, traceback, concurrent.futures as cf, logging
os.environ["MEM0_TELEMETRY"] = "False"
os.environ.setdefault("MEM0_DIR", os.path.abspath("mem0home_" + sys.argv[1].replace("/", "_")))
from mem0 import Memory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import Client, js, POLICY, header
logging.disable(logging.WARNING)

model, keyf = sys.argv[1], sys.argv[2]
NW = int(sys.argv[3]) if len(sys.argv) > 3 else 12
KEYS = [l.strip() for l in open(keyf) if l.strip()]
W = json.load(open("data/worlds.json"))[:NW]
ms = model.replace("/", "_")
os.makedirs("mem0lib", exist_ok=True)
out = "mem0lib/%s.jsonl" % ms
done = {json.loads(l)["k"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
LOCK = threading.Lock()
cl = Client(model, KEYS)


def mk(wid, i):
    return Memory.from_config({
        "llm": {"provider": "openai", "config": {"model": model, "api_key": KEYS[i % len(KEYS)], "openai_base_url": "https://integrate.api.nvidia.com/v1",
                                                 "temperature": 0, "max_tokens": 4000}},
        "embedder": {"provider": "fastembed", "config": {"model": "BAAI/bge-small-en-v1.5"}},
        "vector_store": {"provider": "qdrant", "config": {"collection_name": "w_" + wid, "path": "mem0lib/q_%s_%s" % (ms, wid), "embedding_model_dims": 384, "on_disk": True}},
        "history_db_path": "mem0lib/h_%s_%s.db" % (ms, wid)})


def world(args):
    try:
        _world(args)
    except Exception:
        print("world failed", args[1]["id"], traceback.format_exc()[-600:], flush=True)


def _world(args):
    i, w = args
    wid = w["id"]
    keys = [("%s|%d|cf" % (wid, j)) for j in range(len(w["cf"]))]
    if all(k in done for k in keys):
        return
    m = mk(wid, i)
    marker = "mem0lib/added_%s_%s" % (ms, wid)
    if not os.path.exists(marker):
        for s in w["sessions"]:
            for a in range(3):
                try:
                    m.add([{"role": "user", "content": header(w) + "\n\n" + s}], user_id=wid, infer=True)
                    break
                except Exception as e:
                    print("add error", wid, type(e).__name__, str(e)[:120], flush=True)
        open(marker, "w").write("ok")
    allm = m.get_all(filters={"user_id": wid})
    n_all = len(allm.get("results", allm) if isinstance(allm, dict) else allm)
    seen = set()
    T = []
    for j, c in enumerate(w["cf"]):
        T.append(("%s|%d|cf" % (wid, j), "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"], c["before"]))
        if c["cell"] not in seen:
            seen.add(c["cell"])
            T.append(("%s|%d|cur" % (wid, j), "What is the current status of %s?" % c["cell"], c["before"], c["before"]))
    for k, q, g, before in T:
        if k in done:
            continue
        r = m.search(q, filters={"user_id": wid}, limit=10)
        mem = "\n".join("- " + x["memory"] for x in (r.get("results", r) if isinstance(r, dict) else r))
        p = "\n\n".join([POLICY, header(w), "MEMORY:\n" + (mem or "(empty)"), "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                         "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
        try:
            o = cl.chat(p, 6000, 4)
            if js(o) is None:
                o = cl.chat(p, 24000, 2)
        except Exception:
            continue
        with LOCK:
            open(out, "a", encoding="utf-8").write(json.dumps(dict(k=k, gold=g, before=before, a=str((js(o) or {}).get("status", "EMPTY")).lower(), n_mem=n_all)) + "\n")
    print(wid, "memories", n_all, flush=True)


with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
    list(ex.map(world, list(enumerate(W))))
print(model, "mem0 pass finished", flush=True)
