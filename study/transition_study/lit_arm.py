"""Real-literature arm. python lit_arm.py MODEL KEYS
30 expert-reviewed arcs, existing multi-session transcripts, expert-reviewed items (answerability + gold source ids).
After reading the sessions through a memory design, the system states, for every question, its answerability and which of the arc's
papers the answer depends on (i.e. whose retraction would require revisiting the answer). Gold = expert-reviewed source ids."""
import sys, os, json, collections, concurrent.futures as cf
from run import Client, js, Infra, LOCK, bm25, CAP
H = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(H, "..")
WRITE = {
    "summary": "Keep a concise prose summary of everything a researcher may need later. Rewrite it to include the new session. Output only the new summary.",
    "facts": "Maintain a list of short standalone facts, one per line. Add, update or delete facts. Output only the full updated list.",
    "verdict": "Maintain a list of current conclusions for each research thread. Keep only conclusions. Output only the full updated list.",
    "ledger": "Maintain a typed claim file. For each claim keep: status; scope (method, conditions); supporting source ids; contradicting source ids; and a short revision log. Output only the full updated file.",
}
items = collections.defaultdict(list)
for i in json.load(open(os.path.join(B, "data/items_160.json"), encoding="utf-8")):
    if i["gold_source_ids"]:
        items[i["source_arc_id"]].append(i)
arcs = {}
for l in open(os.path.join(B, "construction/audit/source_arcs_30.jsonl"), encoding="utf-8"):
    a = json.loads(l)
    arcs[a["arc_id"]] = a
TR = json.load(open(os.path.join(B, "data/transcripts.json"), encoding="utf-8"))
model, keyf = sys.argv[1], sys.argv[2]
out = os.path.join(H, "lit", model.replace("/", "_") + ".jsonl")
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["key"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])


def ep(arc, d):
    key = arc + "|" + d
    if key in done or not items[arc]:
        return
    S = TR[arc]["sessions"]
    mem = ""
    try:
        if d in WRITE:
            for s in S:
                o = cl.chat("CURRENT MEMORY:\n%s\n\nNEW SESSION:\n%s\n\nTASK:\n%s Stay under %d characters." % (mem or "(empty)", s, WRITE[d], CAP))
                if not o.startswith("__ERROR__"):
                    mem = o[:CAP]
        its = items[arc]
        q = "\n".join("Q%d. %s" % (n + 1, i["question"]) for n, i in enumerate(its))
        if d == "full":
            c = "SESSION HISTORY:\n" + "\n\n".join(S)
        elif d == "rag":
            c = "RETRIEVED SESSIONS:\n" + "\n\n".join(bm25(arcs[arc]["arc_title"] + " " + q, S))
        else:
            c = "MEMORY:\n" + mem
        P = "\n".join("- %s: %s (%s)" % (p["paper_id"], p["title"], p["citation"]) for p in arcs[arc]["source_papers"])
        o = cl.chat(c + "\n\nCANDIDATE PAPERS:\n" + P + "\n\nQUESTIONS:\n" + q + "\n\nTASK:\nUsing only the material above, for each question give its answerability from "
                    "that material and list exactly those candidate papers whose retraction would require revisiting the answer. Return one JSON object mapping "
                    "\"Q1\"... to {\"answerability\": \"answerable|ambiguous|unanswerable\", \"depends_on\": [paper ids]}. Output JSON only.")
    except Infra as e:
        print("INFRA", key, e, flush=True)
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(key=key, model=model, arc=arc, design=d, raw=o, parsed=js(o), mem=mem, n=len(S))) + "\n")
        print(key, flush=True)


with cf.ThreadPoolExecutor(12) as ex:
    list(ex.map(lambda a: ep(*a), [(a, d) for a in sorted(items) for d in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["full", "rag", *WRITE])]))
