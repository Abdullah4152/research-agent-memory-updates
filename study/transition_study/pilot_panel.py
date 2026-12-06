"""Controlled diagnostic study (12 expert-reviewed construction-audit questions x 3 5DP conditions) re-run on the SAME model panel
as the counterfactual study. Prompts are the archived ones (construction/pilot_12q/diagnostic_prompts.jsonl), unchanged, plus one
appended instruction asking for a structured line so status, answerability and cited sources can be scored deterministically
against the expert scoring reference (no judge). python pilot_panel.py MODEL KEYS"""
import sys, os, json, csv, concurrent.futures as cf, urllib.request
import run
from run import Client, js, Infra, LOCK

_o = urllib.request.urlopen
run.urllib.request.urlopen = lambda r, timeout=None: _o(r, timeout=540)
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "construction", "pilot_12q")
STAT = ["supported", "supported_within_scope", "supported_by_cross_paper_synthesis", "revised_by_later_evidence",
        "mixed_or_conditional", "mixed_with_preserved_contradiction", "insufficient_evidence", "refuted"]
TAIL = ("\n\nAfter your answer, add one final line containing only a JSON object: {\"answerability\": \"answerable|unanswerable|ambiguous\", "
        "\"status\": \"" + "|".join(STAT) + "\", \"source_ids\": [ids you relied on]}.")


def main():
    model, keyf = sys.argv[1], sys.argv[2]
    L = [json.loads(l) for l in open(os.path.join(P, "diagnostic_prompts.jsonl"), encoding="utf8")]
    os.makedirs(os.path.join(HERE, "pilot"), exist_ok=True)
    f = os.path.join(HERE, "pilot", model.replace("/", "_") + ".jsonl")
    done = {(json.loads(l)["question_id"], json.loads(l)["condition"]) for l in open(f, encoding="utf8")} if os.path.exists(f) else set()
    cl = Client(model, [l.strip() for l in open(keyf) if l.strip()])

    def one(x):
        if (x["question_id"], x["condition"]) in done:
            return
        try:
            o = cl.chat(x["prompt"] + TAIL, 8000, 4)
        except Infra:
            return
        j = None
        k = o.rfind("{")
        while k >= 0 and j is None:
            j = js(o[k:]); k = o.rfind("{", 0, k)
        with LOCK:
            open(f, "a", encoding="utf8").write(json.dumps(dict(question_id=x["question_id"], condition=x["condition"], model=model,
                                                                  response=o, parsed=j)) + "\n")

    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(one, L))
    print(model, "pilot finished", flush=True)


if __name__ == "__main__":
    main()
