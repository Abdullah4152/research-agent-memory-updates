"""Deterministic scoring of the panel re-run of the 12-question controlled diagnostic study (no judge).
Status: exact label match against the expert reference; coarse status: supported-family / revised / mixed-family / insufficient.
Answerability: exact match. Sources: F1 of cited ids against the expert gold source ids. Writes results/pilot.json."""
import json, glob, csv, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = {r["question_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "..", "construction", "pilot_12q", "scoring_reference_by_question.csv"), encoding="utf8"))}
COARSE = {"supported": "sup", "supported_within_scope": "sup", "supported_by_cross_paper_synthesis": "sup", "revised_by_later_evidence": "rev",
          "mixed_or_conditional": "mix", "mixed_with_preserved_contradiction": "mix", "insufficient_evidence": "ins", "refuted": "ref"}
CONDS = ["partial-source", "gold-source", "gold-memory-state"]
out = {}
for f in sorted(glob.glob(os.path.join(HERE, "pilot", "*.jsonl"))):
    m = os.path.basename(f)[:-6]
    R = {}
    for l in open(f, encoding="utf8"):
        x = json.loads(l); R[x["question_id"], x["condition"]] = x
    res = {}
    for c in CONDS:
        rows = []
        for q, g in G.items():
            x = R.get((q, c))
            if x is None:
                continue
            p = x["parsed"] or {}
            st = str(p.get("status", "")).strip().lower()
            gold_src = set(s for s in g["source_ids"].split("|") if s)
            ps = set(map(str, p.get("source_ids") or []))
            f1 = 2 * len(ps & gold_src) / (len(ps) + len(gold_src)) if ps or gold_src else 1.0
            unres_gold = COARSE[g["expected_status"]] in ("mix", "ins")
            rows.append(dict(status=st == g["expected_status"], coarse=COARSE.get(st) == COARSE[g["expected_status"]],
                             answ=str(p.get("answerability", "")).lower() == g["answerability"], f1=f1, parsed=bool(p),
                             collapse=unres_gold and COARSE.get(st) in ("sup", "rev", "ref"), unres=unres_gold))
        if rows:
            n_un = sum(r["unres"] for r in rows)
            res[c] = dict(n=len(rows), status=100 * np.mean([r["status"] for r in rows]), coarse=100 * np.mean([r["coarse"] for r in rows]),
                          answ=100 * np.mean([r["answ"] for r in rows]), src_f1=100 * np.mean([r["f1"] for r in rows]),
                          parsed=100 * np.mean([r["parsed"] for r in rows]),
                          collapse=sum(r["collapse"] for r in rows), unresolved_items=n_un)
    out[m] = res
    for c, s in res.items():
        print("%-40s %-18s n=%2d status %5.1f coarse %5.1f answ %5.1f srcF1 %5.1f parsed %5.1f collapse %d/%d" %
              (m, c, s["n"], s["status"], s["coarse"], s["answ"], s["src_f1"], s["parsed"], s["collapse"], s["unresolved_items"]))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "pilot.json"), "w"), indent=1)
