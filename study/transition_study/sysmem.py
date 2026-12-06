"""Deployed-style memory systems on the same worlds, then one-probe-per-call counterfactual scoring.
python sysmem.py MODEL KEYS [systems] [n_worlds]

Systems (each re-implemented with its published prompts; vendored in vendor/):
  mem0    Mem0 default pipeline: FACT_RETRIEVAL_PROMPT extracts facts from each session; the top-10 existing memories most
          similar to each new fact (BM25 here, embeddings in Mem0) go to DEFAULT_UPDATE_MEMORY_PROMPT, which returns
          ADD/UPDATE/DELETE/NONE events. Read side: top-10 memories for the probe text (Mem0 search default).
  zep     Graphiti (Zep) pipeline: edge() extracts fact triples between entities from each episode (entities supplied:
          claims, conditions, and source ids named in the episode); each new edge is checked with resolve_edge() against
          the 10 most similar stored edges; contradicted edges are invalidated (kept, with invalid_at), never deleted.
          Read side: top-10 edges for the probe text with their episode and validity, as Zep search returns them.
  letta   MemGPT/Letta pattern: an editable core-memory block (<= 2,000 characters) rewritten by the agent after each
          session, plus conversation search over the full archive (BM25 top-3 sessions) at read time.
  notes   Free notes written WITHOUT the evidence policy in the prompt (policy-agnostic writer); read with the policy.
Probes, oracle and scoring are identical to perprobe.py."""
import sys, os, json, re, types, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK, POLICY, header, bm25

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
import mem0_prompts as M0
g = types.ModuleType("graphiti_core"); g.__path__ = [os.path.join(HERE, "vendor")]; sys.modules["graphiti_core"] = g
gp = types.ModuleType("graphiti_core.prompts"); gp.__path__ = [os.path.join(HERE, "vendor", "graphiti_prompts")]; sys.modules["graphiti_core.prompts"] = gp
from graphiti_core.prompts import extract_edges as GE, dedupe_edges as GD

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
CORE = 2000


def msgs(ms):
    return "\n\n".join(("SYSTEM:\n" if m.role == "system" else "") + m.content for m in ms)


def session_body(s):
    return "\n".join(l for l in s.split("\n") if not l.startswith("###"))


# ------------------------------------------------------------------ writers
def write_mem0(cl, w):
    mem = {}                       # id -> text
    nid = 0
    for t, s in enumerate(w["sessions"]):
        o = cl.chat(M0.FACT_RETRIEVAL_PROMPT + "\n\nInput:\nuser: " + session_body(s), 4000, 4)
        facts = (js(o) or {}).get("facts") or []
        facts = [str(f) for f in facts if str(f).strip()]
        if not facts:
            continue
        old_ids = set()
        if mem:
            ids, texts = list(mem), [mem[i] for i in mem]
            for f in facts:
                for x in bm25(f, texts, 10):
                    old_ids.add(ids[texts.index(x)])
        # Mem0 maps ids to small integers for the LLM, then back
        idmap = {str(k): i for k, i in enumerate(sorted(old_ids, key=int))}
        old = [{"id": k, "text": mem[i]} for k, i in idmap.items()]
        o = cl.chat(M0.get_update_memory_messages(old, json.dumps(facts)), 6000, 4)
        for e in (js(o) or {}).get("memory") or []:
            ev, txt, k = str(e.get("event", "")).upper(), str(e.get("text", "")), str(e.get("id", ""))
            if ev == "ADD" and txt:
                mem[str(nid)] = txt; nid += 1
            elif ev == "UPDATE" and k in idmap and txt:
                mem[idmap[k]] = txt
            elif ev == "DELETE" and k in idmap:
                mem.pop(idmap[k], None)
    return {"memories": mem}


def entities(w, s):
    ents = [{"id": i, "name": c, "entity_types": ["Claim"], "summary": v[0]} for i, (c, v) in enumerate(w["claims"].items())]
    conds = sorted({k for v in w["claims"].values() for k in v[1]})
    ents += [{"id": len(ents) + i, "name": k, "entity_types": ["Condition"]} for i, k in enumerate(conds)]
    srcs = sorted(set(re.findall(r"\b([A-Z][a-z]+\d{1,3})\b", s)))
    ents += [{"id": len(ents) + i, "name": x, "entity_types": ["Source"]} for i, x in enumerate(srcs)]
    return ents


def write_zep(cl, w):
    edges = []                      # dict(fact, src, tgt, episode, invalid_at)
    prev = []
    for t, s in enumerate(w["sessions"]):
        body = session_body(s)
        ctxd = {"previous_episodes": prev[-4:], "episode_content": body, "nodes": entities(w, body),
                "reference_time": "session %d" % (t + 1), "custom_extraction_instructions": ""}
        o = cl.chat(msgs(GE.edge(ctxd)) + "\n\nReturn JSON: {\"edges\": [{\"source_entity_name\", \"target_entity_name\", \"relation_type\", \"fact\", \"valid_at\", \"invalid_at\"}]}. Output JSON only.", 6000, 4)
        new = [e for e in ((js(o) or {}).get("edges") or []) if isinstance(e, dict) and e.get("fact")]
        prev.append(body)
        for e in new:
            ne = {"fact": str(e["fact"]), "src": e.get("source_entity_name"), "tgt": e.get("target_entity_name"), "episode": t + 1, "invalid_at": None}
            live = [x for x in edges if x["invalid_at"] is None]
            cand = bm25(ne["fact"], [x["fact"] for x in live], 10) if live else []
            cidx = [next(x for x in live if x["fact"] == c) for c in cand]
            if cidx:
                ctxr = {"existing_edges": json.dumps([{"idx": i, "fact": x["fact"]} for i, x in enumerate(cidx)]),
                        "edge_invalidation_candidates": "[]", "new_edge": json.dumps({"fact": ne["fact"]})}
                o = cl.chat(msgs(GD.resolve_edge(ctxr)) + "\n\nReturn JSON: {\"duplicate_facts\": [idx], \"contradicted_facts\": [idx]}. Output JSON only.", 4000, 4)
                r = js(o) or {}
                for i in r.get("contradicted_facts") or []:
                    if isinstance(i, int) and 0 <= i < len(cidx):
                        cidx[i]["invalid_at"] = t + 1
                if any(isinstance(i, int) and 0 <= i < len(cidx) for i in (r.get("duplicate_facts") or [])):
                    continue
            edges.append(ne)
    return {"edges": edges}


LETTA = ("You are a MemGPT/Letta agent. Your core memory block is always in context and is limited to %d characters; older messages "
         "leave the context window but remain searchable in recall storage. After reading the new session, rewrite your core memory "
         "block so it holds what you will need later (use it like core_memory_append / core_memory_replace). Output only the full "
         "updated core memory block.") % CORE
NOTES = ("Maintain whatever notes you will need to answer future questions about these claims accurately. Rewrite the notes to include "
         "the new session. Stay under 4000 characters. Output only the full updated notes.")


def write_block(cl, w, instr, cap, policy):
    mem = ""
    for s in w["sessions"]:
        parts = ([POLICY] if policy else []) + [header(w), "CURRENT MEMORY:\n" + (mem or "(empty)"), "NEW SESSION:\n" + s, "TASK:\n" + instr]
        o = cl.chat("\n\n".join(parts), 6000, 4)
        if not o.startswith("__ERROR__"):
            mem = o[:cap]
    return {"block": mem}


# ------------------------------------------------------------------ readers
def context(sysname, w, st, q):
    if sysname == "mem0":
        ids = list(st["memories"]); texts = [st["memories"][i] for i in ids]
        return "MEMORIES (top 10 by relevance):\n" + ("\n".join("- " + x for x in bm25(q, texts, 10)) if texts else "(empty)")
    if sysname == "zep":
        E = st["edges"]
        if not E:
            return "FACTS:\n(empty)"
        top = bm25(q, [e["fact"] for e in E], 10)
        out = []
        for f in top:
            e = next(x for x in E if x["fact"] == f)
            out.append("- %s (from session %d%s)" % (f, e["episode"], ", invalidated at session %d" % e["invalid_at"] if e["invalid_at"] else ""))
        return "FACTS (top 10 by relevance, with validity):\n" + "\n".join(out)
    if sysname == "letta":
        return "CORE MEMORY:\n" + (st["block"] or "(empty)") + "\n\nRECALL SEARCH RESULTS:\n" + "\n\n".join(bm25(q, w["sessions"], 3))
    return "MEMORY:\n" + (st["block"] or "(empty)")


def ask(cl, w, c, q):
    p = "\n\n".join([POLICY, header(w), c, "TASK:\n" + q + "\nIf the material above does not determine the answer, reply undetermined. "
                     "Return one JSON object: {\"status\": \"supported|refuted|contested|insufficient|undetermined\"}. Output JSON only."])
    o = cl.chat(p, 6000, 4)
    if js(o) is None:
        o = cl.chat(p, 24000, 2)
    return str((js(o) or {}).get("status", "EMPTY")).strip().lower()


def main():
    model, keyf = sys.argv[1], sys.argv[2]
    systems = sys.argv[3].split(",") if len(sys.argv) > 3 else ["mem0", "zep", "letta", "notes"]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    W = json.load(open(os.path.join(HERE, "data", "worlds.json")))[:n]
    os.makedirs(os.path.join(HERE, "systems"), exist_ok=True)
    mf = os.path.join(HERE, "systems", model.replace("/", "_") + ".mem.jsonl")
    pf = os.path.join(HERE, "systems", model.replace("/", "_") + ".probes.jsonl")
    cl = Client(model, [l.strip() for l in open(keyf) if l.strip()], rpm=int(os.environ.get("RPM", "20")))
    have = {}
    if os.path.exists(mf):
        for l in open(mf, encoding="utf-8"):
            r = json.loads(l); have[r["world"], r["system"]] = r["state"]

    def build(job):
        w, sname = job
        if (w["id"], sname) in have:
            return
        try:
            st = {"mem0": lambda: write_mem0(cl, w), "zep": lambda: write_zep(cl, w),
                  "letta": lambda: write_block(cl, w, LETTA, CORE, True), "notes": lambda: write_block(cl, w, NOTES, 4000, False)}[sname]()
        except Infra as e:
            print("INFRA build", w["id"], sname, e, flush=True); return
        with LOCK:
            have[w["id"], sname] = st
            open(mf, "a", encoding="utf-8").write(json.dumps(dict(world=w["id"], system=sname, state=st)) + "\n")
            print("built", w["id"], sname, flush=True)

    with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "12"))) as ex:
        list(ex.map(build, [(w, s) for w in W for s in systems]))

    done = {json.loads(l)["k"] for l in open(pf, encoding="utf-8")} if os.path.exists(pf) else set()
    T = []
    for w in W:
        for sname in systems:
            if (w["id"], sname) not in have:
                continue
            seen = set()
            for i, c in enumerate(w["cf"]):
                T.append(("%s|%s|%d|cf" % (w["id"], sname, i), w, sname, "%s After that single event (nothing else changes), what is the status of %s?" % (c["text"], c["cell"]), c["after"], c["before"]))
                if c["cell"] not in seen:
                    seen.add(c["cell"])
                    T.append(("%s|%s|%d|cur" % (w["id"], sname, i), w, sname, "What is the current status of %s?" % c["cell"], c["before"], c["before"]))
    T = [x for x in T if x[0] not in done]
    print(model, "probes todo", len(T), flush=True)

    def one(x):
        k, w, sname, q, gold, before = x
        try:
            a = ask(cl, w, context(sname, w, have[w["id"], sname], q), q)
        except Infra:
            return
        with LOCK:
            open(pf, "a", encoding="utf-8").write(json.dumps(dict(k=k, q=q, gold=gold, before=before, a=a)) + "\n")

    with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "12"))) as ex:
        list(ex.map(one, T))
    print(model, "systems finished", flush=True)


if __name__ == "__main__":
    main()
