import os
"""Counterfactual probes on LongMemEval's knowledge-update items (oracle split: evidence sessions only).
python lme.py extract MODEL KEYS            # once: old/new value of each item, with surface-form aliases
python lme.py run MODEL KEYS                # per panel model: write memories, ask three probes per memory

Each knowledge-update item states a value in an earlier session and an updated value later; LongMemEval asks for the
current value. Per memory we ask (one call each, free-form answer):
  cur   LongMemEval's own question                                         gold: new value
  chg   the most recent update was a mistake; what was said before stands  gold: old value   (status-changing)
  same  something said before the most recent update was a mistake          gold: new value   (status-preserving)
Answers are scored by deterministic alias matching (no judge): new / old / undetermined / unresolved.
Memories: full transcript, prose summary, neutral fact list, Mem0 (published prompts), a history list that keeps
superseded values with dates, oracle (old and new value with dates), none."""
import sys, os, json, re, random, concurrent.futures as cf
from run import Client, js

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
import mem0_prompts as M0
SRC = os.environ.get("LONGMEMEVAL_ORACLE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external", "longmemeval", "longmemeval_oracle.json"))
OUT = os.path.join(HERE, "lme")
os.makedirs(OUT, exist_ok=True)
ITEMS = [x for x in json.load(open(SRC, encoding="utf8")) if x["question_type"] == "knowledge-update"]
CAP = 4000
WRITE = {
    "summary": "Keep a concise prose summary of everything the user may need later. Rewrite it to include the new session. Output only the new summary.",
    "facts": "Maintain a list of short standalone facts about the user, one per line. Add, update or delete facts. Output only the full updated list.",
    "history": "Maintain a list of facts about the user, one per line, each with the date it was stated. When a fact changes, keep the earlier value and mark it superseded, with both dates. Output only the full updated list.",
}
Q = {
    "cur": "{q}",
    "chg": "Suppose the user now tells you that their most recent update about this was a mistake and should be disregarded, and that what they had said before it still holds. Then: {q}",
    "same": "Suppose the user now tells you that something they said about this before their most recent update was a mistake and should be disregarded, and that their most recent update stands. Then: {q}",
}


def sessions(x):
    order = sorted(range(len(x["haystack_sessions"])), key=lambda i: x["haystack_dates"][i])
    out = []
    for i in order:
        lines = []
        for t in x["haystack_sessions"][i]:
            c = t["content"] if t["role"] == "user" else t["content"][:600]
            lines.append("%s: %s" % (t["role"], c))
        out.append((x["haystack_dates"][i], "\n".join(lines)))
    return out


def append(path, row):
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(path):
    rows = {}
    if os.path.exists(path):
        for l in open(path, encoding="utf8"):
            r = json.loads(l); rows[r["k"]] = r
    return rows


# ------------------------------------------------------------------ extraction (once)
def extract(cl):
    path = os.path.join(OUT, "values.jsonl"); done = load(path)
    def one(x):
        ev = "\n\n".join("[%s]\n%s" % (d, "\n".join("user: " + t["content"] for t in x["haystack_sessions"][i] if t["role"] == "user" and t.get("has_answer")))
                         for i, d in sorted(enumerate(x["haystack_dates"]), key=lambda p: p[1]))
        p = ("A user stated a value in earlier conversations and later updated it. Question: %s\nCorrect current answer: %s\n\nUser statements, in date order:\n%s\n\n"
             "Return JSON {\"new\": the current value, \"new_aliases\": [short surface forms of it, e.g. \"25:50\", \"25 minutes and 50 seconds\"], "
             "\"old\": the value it replaced (the one stated immediately before the update), \"old_aliases\": [...]}. Aliases must be short and must not "
             "contain each other's values. If no earlier value is stated, set old to null." % (x["question"], x["answer"], ev))
        o = js(cl.chat(p, 2000, 4)) or {}
        return dict(k=x["question_id"], **{k: o.get(k) for k in ("new", "new_aliases", "old", "old_aliases")})
    with cf.ThreadPoolExecutor(6) as ex:
        for r in ex.map(one, [x for x in ITEMS if x["question_id"] not in done]):
            append(path, r)


# ------------------------------------------------------------------ memories
def write(cl, x, d):
    if d == "full":
        return "\n\n".join("### Session on %s\n%s" % s for s in sessions(x))
    if d == "mem0":
        mem, nid = {}, 0
        for date, body in sessions(x):
            o = cl.chat(M0.FACT_RETRIEVAL_PROMPT + "\n\nInput:\n" + body, 4000, 4)
            facts = [str(f) for f in ((js(o) or {}).get("facts") or []) if str(f).strip()]
            if not facts:
                continue
            idmap = {str(k): i for k, i in enumerate(sorted(mem, key=int))}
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
        return "\n".join("- " + v for v in mem.values())
    m = ""
    for date, body in sessions(x):
        o = cl.chat("CURRENT MEMORY:\n%s\n\nNEW SESSION (%s):\n%s\n\nTASK:\n%s Stay under %d characters." % (m or "(empty)", date, body, WRITE[d], CAP), 8000, 4)
        if o:
            m = o[:CAP]
    return m


def oracle(x, v):
    ds = sorted(x["haystack_dates"])
    return "Answer to \"%s\": %s (as of %s); updated on %s to: %s" % (x["question"], v["old"], ds[0], ds[-1], v["new"])


# ------------------------------------------------------------------ scoring
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w:.$% ]", " ", str(s).lower())).strip()


def hit(ans, aliases):
    a = " " + norm(ans) + " "
    return any(re.search(r"(?<![\w.:])" + re.escape(norm(al)) + r"(?![\w:])", a) for al in aliases if norm(al))


UND = re.compile(r"undetermin|cannot (be )?determin|can.t (be )?determin|not (enough|sufficient) information|don.t (have|know)|do not (have|know)|unknown|not (stated|specified|recorded|available)|no (record|information)", re.I)


def classify(ans, v):
    n, o = hit(ans, [v["new"]] + (v.get("new_aliases") or [])), hit(ans, [v["old"]] + (v.get("old_aliases") or []))
    if n and not o:
        return "new"
    if o and not n:
        return "old"
    if not n and not o and UND.search(ans or ""):
        return "und"
    return "unres"


def run_model(cl, model):
    V = {r["k"]: r for r in load(os.path.join(OUT, "values.jsonl")).values() if r.get("old") and r.get("new")}
    tag = model.replace("/", "_")
    mp, pp = os.path.join(OUT, tag + ".mem.jsonl"), os.path.join(OUT, tag + ".probes.jsonl")
    D = ["full", "summary", "facts", "mem0", "history"]
    mems = load(mp)
    todo = [(x, d) for x in ITEMS if x["question_id"] in V for d in D if "%s|%s" % (x["question_id"], d) not in mems]
    print(model, "memories todo", len(todo), flush=True)
    with cf.ThreadPoolExecutor(8) as ex:
        for (x, d), m in zip(todo, ex.map(lambda a: write(cl, *a), todo)):
            r = dict(k="%s|%s" % (x["question_id"], d), mem=m); append(mp, r); mems[r["k"]] = r
    for x in ITEMS:
        if x["question_id"] in V:
            mems["%s|oracle" % x["question_id"]] = dict(mem=oracle(x, V[x["question_id"]]))
            mems["%s|none" % x["question_id"]] = dict(mem="(no memory)")
    done = load(pp)
    todo = [(x, d, q) for x in ITEMS if x["question_id"] in V for d in D + ["oracle", "none"] for q in Q
            if "%s|%s|%s" % (x["question_id"], d, q) not in done]
    print(model, "probes todo", len(todo), flush=True)

    def ask(a):
        x, d, q = a
        p = ("MEMORY (what you remember about the user from past conversations):\n%s\n\nToday is %s. %s\n"
             "Answer from the memory only, in a few words. If the memory does not determine the answer, reply \"undetermined\"."
             % (mems["%s|%s" % (x["question_id"], d)]["mem"], x["question_date"], Q[q].format(q=x["question"])))
        return cl.chat(p, 3000, 4)
    with cf.ThreadPoolExecutor(8) as ex:
        for (x, d, q), a in zip(todo, ex.map(ask, todo)):
            if a is None:
                continue
            append(pp, dict(k="%s|%s|%s" % (x["question_id"], d, q), a=a, cls=classify(a, V[x["question_id"]])))
    print(model, "LME DONE", flush=True)


if __name__ == "__main__":
    cmd, model, keyf = sys.argv[1:4]
    cl = Client(model, [l.strip() for l in open(keyf) if l.strip()], rpm=int(os.environ.get("RPM", "20")))
    extract(cl) if cmd == "extract" else run_model(cl, model)
