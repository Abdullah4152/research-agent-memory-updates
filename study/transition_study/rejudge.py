"""Cross-family judges on existing responses. python rejudge.py MODEL KEYS
Targets: the 120 human-calibrated responses, every main-study response passing the paper's selected checks, and 160 verbatim gold answers.
Uses the paper's original judge prompt unchanged."""
import sys, os, json, csv, concurrent.futures as cf
H = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(H, "..")
sys.path.insert(0, os.path.join(B, "code"))
sys.path.insert(0, H)
from runner import JUDGE_TMPL, response_text
from run import Client, js, Infra, LOCK

model, keyf = sys.argv[1], sys.argv[2]
J = lambda f: [json.loads(l) for l in open(os.path.join(B, f), encoding="utf-8")]
items = {i["question_id"]: i for i in json.load(open(os.path.join(B, "data/items_160.json"), encoding="utf-8"))}
want = {x["record_id"]: "human" for x in J("human_calibration/results/key_and_judge_verdicts_FROZEN.jsonl")}
for r in csv.DictReader(open(os.path.join(B, "scores/per_item_scores.csv"), encoding="utf8")):
    if r["study"] == "main" and r["fidelity"] == "correct" and r["unsupported"] == "False" and float(r["src_r"] or 0) >= .5:
        want.setdefault(r["record_id"], "gapbase")
tasks = []
for m in ["gptoss20b", "lightning30", "llama32-11b", "mistralnemo", "nano30"]:
    for r in J("scores/raw/responses_%s.jsonl" % m):
        if r["record_id"] in want and r["question_id"] in items:
            tasks.append((r["record_id"], want[r["record_id"]], r["question_id"], response_text(r)))
for c in J("data/judge_controls_v2.jsonl"):
    if c["variant"] == "gold_verbatim":
        tasks.append((c["record_id"], "gold", c["question_id"], response_text({"parsed": json.loads(c["response_json"])})))
os.makedirs(os.path.join(H, "rejudge"), exist_ok=True)
out = os.path.join(H, "rejudge", model.replace("/", "_") + ".jsonl")
done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])


def one(t):
    i, kind, q, resp = t
    if i in done:
        return
    it = items[q]
    p = JUDGE_TMPL.format(question=it["question"], gold=it["gold_final"], evidence=it["evidence_text"][:3000],
                          answerability=it["expert_answerability_label"], status=it["gold_status"], source_ids=", ".join(it["gold_source_ids"]),
                          method_slots=json.dumps(it["gold_method_slots"]), condition_slots=json.dumps(it["gold_condition_slots"]),
                          category=it["category"], response=resp)
    try:
        o = cl.chat(p, 5000)
    except Infra:
        return
    with LOCK:
        open(out, "a", encoding="utf-8").write(json.dumps(dict(id=i, kind=kind, q=q, j=js(o))) + "\n")


with cf.ThreadPoolExecutor(14) as ex:
    list(ex.map(one, tasks))
print(model, "done", len(tasks))
