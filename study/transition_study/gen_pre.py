"""Outcome rows for the predictions table (Appendix app:pre) on the three-model panel -> results/app_pre_rows.tex"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(HERE, "results", "final_panel.json")))
P = json.load(open(os.path.join(HERE, "results", "panel.json")))
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
N = ["Super", "Ultra", "MiniMax"]
pm = F["per_model"]


def span(v, f="%.0f"):
    v = [x for x in v if x == x]  # drop NaN
    lo, hi = min(v), max(v)
    return (f % lo) if (f % lo) == (f % hi) else (f % lo) + "--" + (f % hi)


tau = F["F1_tau_vs_cf"]
cur_gap = [P["ledger"][m]["cur"] - P["verdict"][m]["cur"] for m in M]
cf_gap = [P["ledger"][m]["bal"] - P["verdict"][m]["bal"] for m in M]
nf = [d for d in ("rag", "summary", "facts", "verdict", "ledger")]
rows = [
    (r"P1 recall vs.\ fidelity ranking",
     r"Holds (batched protocol). Recall is the share of reported effect sizes a memory reproduces when asked for a named source. Recall and counterfactual accuracy rank the six designs differently on every model (Kendall $\tau$ between the recall and counterfactual rankings %s for %s); \textsc{Ledger}, which stores sources but not effect sizes, recalls %s\%%, against %s\%% for the transcript, %s\%% for retrieval, %s\%% for the summary, %s\%% for the fact list and %s\%% for conclusions only."
     % (", ".join("%.2f" % tau[m]["recall"] for m in M), ", ".join(N), span([pm[m]["ledger"]["recall"] for m in M]),
        span([pm[m]["full"]["recall"] for m in M]), span([pm[m]["rag"]["recall"] for m in M]), span([pm[m]["summary"]["recall"] for m in M]),
        span([pm[m]["facts"]["recall"] for m in M]), span([pm[m]["verdict"]["recall"] for m in M]))),
    (r"P2 latent error by design",
     r"Holds (batched): among cells whose current status is right, %s\%% are wrong after the event for \textsc{Verdict} and %s\%% for \textsc{Ledger}; \textsc{Facts} ranges %s\%%, following whether sources were kept."
     % (span([pm[m]["verdict"]["latent"] for m in M]), span([pm[m]["ledger"]["latent"] for m in M]), span([pm[m]["facts"]["latent"] for m in M]))),
    (r"P3 verdict close now, behind later",
     (r"Holds (one probe per call, Table~\ref{tab:main}): \textsc{Verdict} trails \textsc{Ledger} by %s points on current status and %s on balanced counterfactual accuracy." % (span(cur_gap, "%.1f"), span(cf_gap, "%.1f")))
     if max(cur_gap) <= 10 else
     (r"Partly (one probe per call, Table~\ref{tab:main}): \textsc{Verdict} trails \textsc{Ledger} by %s points on balanced counterfactual accuracy, but on current status by %s points, which is not close for %s." % (span(cf_gap, "%.1f"), span(cur_gap, "%.1f"), " and ".join("%s (%.1f)" % (N[k], cur_gap[k]) for k in range(3) if cur_gap[k] > 10)))),
    (r"P4 support predicts counterfactual",
     r"Holds (batched, which records support sets; episodes whose counterfactual reply parsed): %.1f\%% with a correct support set vs.\ %.1f\%% without (difference %.1f [%.1f, %.1f]). A count over cells rather than episodes, with unparsed replies scored wrong, gives a difference of %.1f (Appendix~\ref{app:unres})."
     % (F["F3_resolved"]["with_support"], F["F3_resolved"]["without"], F["F3_resolved"]["diff"], F["F3_resolved"]["ci"][0], F["F3_resolved"]["ci"][1], F["F3"]["diff"])),
    (r"P5 two-sided error",
     r"Holds (batched): outside \textsc{Full}, designs both changed cells whose gold status did not change (stability %s\%%) and missed warranted edits (edit accuracy %s\%%)."
     % (span([pm[m][d]["stable"] for m in M for d in nf], "%.1f"), span([pm[m][d]["edit"] for m in M for d in nf], "%.1f"))),
]
tex = "\n".join("%s & %s\\\\" % r for r in rows)
open(os.path.join(HERE, "results", "app_pre_rows.tex"), "w", encoding="utf8").write(tex)
print(tex)
