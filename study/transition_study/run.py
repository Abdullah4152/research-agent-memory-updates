"""Run one model over all memory designs.  python run.py MODEL KEYS [n_worlds] [workers]
Designs: full (whole transcript), rag (BM25 top-3 sessions), summary (free prose rewrite), facts (add/update/delete fact
store), verdict (answer-only table), ledger (typed claim file with supporting sources)."""
import json, os, sys, re, time, random, math, threading, collections, concurrent.futures as cf, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://integrate.api.nvidia.com/v1/chat/completions"
LOCK = threading.Lock()
DESIGNS = ["full", "rag", "summary", "facts", "verdict", "ledger"]
CAP = 4000
POLICY = """EVIDENCE POLICY (applies throughout):
- The status of a claim under a condition depends only on live, independent observations under that same condition.
- supported: at least one supporting and no contradicting; refuted: at least one contradicting and no supporting; contested: both; insufficient: none.
- A retracted source no longer counts. A corrected source counts only under its corrected condition.
- A duplicate or conference version of the same measurements is not an independent observation and never counts.
- Opinions without data, and search-ranking changes, are not evidence and change nothing."""
WRITE = {
    "summary": "Keep a concise prose summary of everything a researcher may need later. Rewrite it to include the new session. Output only the new summary.",
    "facts": "Maintain a list of short standalone facts, one per line. Add facts, update facts, or delete facts that no longer hold. Output only the full updated list.",
    "verdict": "Maintain a table of current conclusions. For each claim and condition keep one line: claim | condition | status (supported/refuted/contested/insufficient). Keep only conclusions. Output only the full updated table.",
    "ledger": "Maintain a typed claim file. For each claim and condition keep: status; live supporting source ids; live contradicting source ids. Also keep a short revision log (session, source, what changed and why) covering retractions, corrections and duplicates. Output only the full updated file.",
}


class Infra(Exception):
    """Transport failure (429/5xx/timeout): the episode is abandoned unlogged and rerun later, never scored as a model error."""


class Client:
    def __init__(self, model, keys, rpm=None):
        rpm = rpm or int(os.environ.get("RPM", "34"))
        self.model, self.keys, self.gap = model, keys, 60.0 / rpm
        self.next = {k: 0.0 for k in keys}

    def key(self):
        with LOCK:
            k = min(self.keys, key=lambda x: self.next[x])
            t = max(time.time(), self.next[k])
            self.next[k] = t + self.gap
        time.sleep(max(0, t - time.time()))
        return k

    def chat(self, prompt, max_tokens=6000, attempts=9):
        # `attempts` bounds non-rate-limit tries (as before the rate-limit fix); rate limits (429) have their own
        # budget of 40 long waits; empty replies are deterministic at temperature 0 and stop after 3.
        last, empties, soft, rl = None, 0, 0, 0
        while True:
            if empties >= min(3, attempts) or empties + soft >= attempts:
                break
            body = dict(model=self.model, messages=[dict(role="user", content=prompt)], max_tokens=max_tokens, temperature=0)
            req = urllib.request.Request(API, json.dumps(body).encode(), {"Authorization": "Bearer " + self.key(), "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=240) as r:
                    j = json.load(r)
                c = j["choices"][0]["message"].get("content") or ""
                c = re.sub(r"<think>.*?</think>", "", c, flags=re.S).strip()
                if c:
                    return c
                last = "empty:" + str(j["choices"][0].get("finish_reason"))
                empties += 1
            except urllib.error.HTTPError as e:
                last = "http%d" % e.code
                if e.code in (400, 404, 422):
                    break
                if e.code == 429 and rl < 40:
                    rl += 1
                    time.sleep(20 + 20 * random.random())
                    continue
            except Exception as e:
                last = type(e).__name__
            if not str(last).startswith("empty"):
                soft += 1
            time.sleep(min(2 ** soft, 45) + random.random())
        if not str(last).startswith("empty"):
            raise Infra(last)
        return "__ERROR__ " + str(last)


def js(t):
    i, j = t.find("{"), t.rfind("}")
    if i < 0:
        return None
    for s in (t[i:j + 1], re.sub(r",\s*([}\]])", r"\1", t[i:j + 1])):
        try:
            o = json.loads(s)
            return o if isinstance(o, dict) else None
        except Exception:
            pass
    return None


def toks(s):
    return re.findall(r"[A-Za-z0-9]+", s.lower())


def bm25(q, docs, k=3):
    D = [toks(d) for d in docs]
    n, avg = len(D), sum(map(len, D)) / len(D)
    df = collections.Counter(w for d in D for w in set(d))
    sc = []
    for i, d in enumerate(D):
        tf = collections.Counter(d)
        sc.append((-sum(math.log(1 + (n - df[w] + .5) / (df[w] + .5)) * tf[w] * 2.2 / (tf[w] + 1.2 * (.25 + .75 * len(d) / avg)) for w in set(toks(q)) if w in tf), i))
    return [docs[i] for i in sorted(i for _, i in sorted(sc)[:k])]


def header(w):
    return "CLAIMS AND CONDITIONS:\n" + "\n".join("- %s: %s. Conditions: %s" % (c, v[0], ", ".join(v[1])) for c, v in w["claims"].items())


def ctx(design, w, t, mem, q):
    if design == "full":
        return "SESSION HISTORY:\n" + "\n\n".join(w["sessions"][:t])
    if design == "rag":
        return "RETRIEVED SESSIONS:\n" + "\n\n".join(bm25(q, w["sessions"][:t]))
    return "MEMORY:\n" + (mem or "(empty)")


def q_state(w):
    return ("Report the current state of every claim under every condition. Return one JSON object mapping \"C1|condition\" to "
            "{\"status\": \"supported|refuted|contested|insufficient\", \"for\": [live independent supporting source ids], "
            "\"against\": [live independent contradicting source ids]}. Include exactly these keys: "
            + json.dumps(list(w["gold"][0])) + ". Output JSON only.")


def q_recall(w):
    return ("For each source, give the measured effect index it originally reported. Return one JSON object mapping source id to number, or null if "
            "unknown. Sources: " + ", ".join(x["source"] for x in w["recall"]) + ". Output JSON only.")


def q_cf(w):
    L = "\n".join("H%d. %s After that single event, what is the status of %s?" % (i + 1, c["text"], c["cell"]) for i, c in enumerate(w["cf"]))
    return ("Each question below is an independent hypothetical: start from the current state, apply only that one event, and give the resulting status. "
            "Hypotheticals do not accumulate.\n" + L + "\nReturn one JSON object mapping \"H1\"... to supported|refuted|contested|insufficient. Output JSON only.")


def episode(cl, w, design, probe_every, log, done):
    key = "%s|%s|%s" % (cl.model, w["id"], design)
    if key in done:
        return
    mem, rec = "", dict(key=key, model=cl.model, world=w["id"], design=design, states={}, mems=[], errs=0)

    def ask(q, t):
        o = cl.chat("\n\n".join([POLICY, header(w), ctx(design, w, t, mem, q), "TASK:\n" + q]))
        rec["errs"] += o.startswith("__ERROR__")
        return o

    T = len(w["sessions"])
    for t in range(1, T + 1):
        if design in WRITE:
            o = cl.chat("\n\n".join([POLICY, header(w), "CURRENT MEMORY:\n" + (mem or "(empty)"), "NEW SESSION:\n" + w["sessions"][t - 1],
                                     "TASK:\n" + WRITE[design] + " Stay under %d characters." % CAP]))
            if o.startswith("__ERROR__"):
                rec["errs"] += 1
            else:
                mem = o[:CAP]
            rec["mems"].append(mem)
        if t % probe_every == 0 or t == T:
            o = ask(q_state(w), t)
            rec["states"][str(t)] = js(o) if not o.startswith("__ERROR__") else None
    rec["recall"] = ask(q_recall(w), T)
    rec["cf"] = ask(q_cf(w), T)
    with LOCK:
        open(log, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        print(key, "errs", rec["errs"], flush=True)


def main():
    model, keyf = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    wk = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    W = json.load(open(os.path.join(HERE, "data", "worlds.json")))[:n]
    log = os.path.join(HERE, "raw", model.replace("/", "_") + ".jsonl")
    done = {json.loads(l)["key"] for l in open(log, encoding="utf-8")} if os.path.exists(log) else set()
    cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])
    with cf.ThreadPoolExecutor(wk) as ex:
        for f in [ex.submit(episode, cl, w, d, 2, log, done) for w in W for d in DESIGNS]:
            try:
                f.result()
            except Infra as e:
                print("INFRA", model, e, flush=True)


if __name__ == "__main__":
    main()
