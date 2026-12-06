"""Real-retraction worlds: Section 5.3 paragraph and appendix table.
Reads results/panel.json (run panel_score.py here first) and the encoded chains in realworlds.py.
Writes results/real.json {"para": ..., "app": ...}. With two worlds, no world-clustered interval is reported; n is the probe count."""
import json, os, sys
import realworlds as RW

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, "results", "panel.json")))
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
N = {M[0]: "Super", M[1]: "Ultra", M[2]: "MiniMax"}
D = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]
LAB = {"full": r"\textsc{Full}", "rag": r"\textsc{Rag}", "summary": r"\textsc{Summary}", "facts": r"\textsc{Facts}",
       "verdict": r"\textsc{Verdict}", "ledger": r"\textsc{Ledger}", "oracle": "oracle", "none": "no memory"}
for d in D:
    if P.get(d, {}).get("worlds", 0) < 2:
        sys.exit("real-case arm incomplete: " + d)


def span(d, k):
    v = [P[d][m][k] for m in M]
    lo, hi = min(v), max(v)
    return "%.0f" % lo if round(lo) == round(hi) else "%.0f--%.0f" % (lo, hi)


n = P["full"][M[0]]["n"]
nd = [d for d in ("rag", "summary", "facts", "ledger")]
band = [(d, m, P[d][m]["cur"], P[d][m]["bal"]) for d in nd for m in M]
para = (r"""To check that the result is not an artifact of fictional worlds, we encoded documented retraction and refutation chains (six claims from six episodes) as two further worlds with the same policy, gold and probe generator: STAP cells, arsenic-based DNA in GFAJ-1, Majorana modes in hybrid nanowires, LK-99, and two hydride superconductors. Each paper is one observation under its stated condition and each retraction is applied as published; duplicate versions, evidence-free objections and search-ranking changes are added in the same form as in the fictional worlds (Appendix~\ref{app:real}). On %d balanced probes per model (8 and 12 in the two worlds) the oracle scores %s\%%, and the transcript, summary and ledger %s\%%. Retrieval answers %s\%% of current statuses correctly and scores %s\%% after one event, the level of a memory that never updates. The conclusion-only memory answers %s\%% of current statuses and scores %s\%% after the event, abstaining on %s\%% of probes. The fact list follows the model: %s. So the failures of retrieval and of conclusion-only memory recur, while on these short chains summaries and two of three fact lists reach the ceiling. These episodes are well known: with no memory, MiniMax answers %.0f\%% of current statuses correctly, so pretraining knowledge may help every arm here. Two worlds cannot carry an interval, so we read this only as showing that two of the fictional-world failures appear on real chains (Table~\ref{tab:real})."""
        % (n, span("oracle", "bal"),
           "%.0f--%.0f" % (min(P[d][m]["bal"] for d in ("full", "summary", "ledger") for m in M), max(P[d][m]["bal"] for d in ("full", "summary", "ledger") for m in M)),
           span("rag", "cur"), span("rag", "bal"), span("verdict", "cur"), span("verdict", "bal"), span("verdict", "abst"),
           "; ".join(r"%s %.0f\%% on current status and %.0f\%% after the event" % (N[m], P["facts"][m]["cur"], P["facts"][m]["bal"]) for m in M),
           max(P["none"][m]["cur"] for m in M)))
para = para.replace("the transcript, summary and ledger 100--100", "the transcript, summary and ledger 100")
abs_ = (r"On documented retraction and refutation chains (STAP cells, arsenic life, Majorana modes, LK-99, two hydride superconductors), retrieval and conclusion-only memories fail in the same way, scoring %s\%% and %s\%% against 100\%% for the oracle."
        % (span("rag", "bal"), span("verdict", "bal")))
contrib = r"documented retraction and refutation chains encoded under the same policy (Appendix~\ref{app:real})"

rows = []
for wid, claims, ev in (("r1", RW.R1, RW.E1), ("r2", RW.R2, RW.E2)):
    fate = {e[2]: "retracted" for e in ev if e[1] == "ret"}
    for (s, k, i, c, cond, d, txt) in ev:
        if k not in ("obs", "dup"):
            continue
        rows.append(r"%s & %s & %s & %s & %s & %s\\" % (
            wid, i, c, cond.replace("%", r"\%"), "for" if d > 0 else "against",
            "duplicate" if k == "dup" else fate.get(i, "live")))
claimlines = []
for wid, claims in (("r1", RW.R1), ("r2", RW.R2)):
    for c, (txt, conds) in claims.items():
        claimlines.append(r"\textbf{%s %s}: %s (conditions: %s)." % (wid, c, txt, "; ".join(conds)))
app = (r"""\section{Real Retraction Chains}
\label{app:real}
The two worlds encode six claims from six documented episodes (five with retracted papers, six papers in all, and LK-99, refuted by replications), paraphrased and simplified to one observation per paper and compressed into 20 sessions. """
       + " ".join(claimlines) +
       r""" Retractions follow the published record: Obokata14a and Obokata14b (2014), Zhang18 (2021), Snider20 (2022), Dasenbrock23 (2023) and WolfeSimon11 (2025). The duplicates (a news feature, a conference version, a second preprint on the same samples, a journal version), the evidence-free objections and the search-ranking changes are added in the same form as in the fictional worlds; they test the same policy features and make no claim about the historical record. Status gold, current-status probes and the balanced counterfactual probes are produced by the code that produces them for the fictional worlds. No effect sizes are encoded, so these worlds are used only by the one-probe protocol.
\begin{center}\scriptsize
\captionof{table}{Sources in the two real-chain worlds: the claim and condition each supports or contradicts, and its fate.}
\label{tab:realsrc}
\setlength{\tabcolsep}{3pt}
\rowcolors{2}{gray!8}{white}
\begin{tabular}{llllll}
\toprule
\rowcolor{gray!25}
\textbf{World} & \textbf{Source} & \textbf{Claim} & \textbf{Condition} & \textbf{Dir.} & \textbf{Fate}\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{center}
""")

T3 = json.load(open(os.path.join(HERE, "results", "threeway.json")))
_LB = {"full": r"Transcript (\textsc{Full})", "rag": r"BM25 (\textsc{Rag})", "summary": r"Summary", "facts": r"Fact list (\textsc{Facts})",
       "verdict": r"Conclusions only (\textsc{Verdict})", "ledger": r"Ledger", "oracle": "Oracle: true state", "none": "No memory"}
_rr = []
for d in D:
    _rr.append(_LB[d] + " & " + " && ".join("%.0f & %.0f & %.0f & %.0f" % (P[d][m]["cur"], T3[d][m]["all"]["ok"], T3[d][m]["all"]["abst"], T3[d][m]["all"]["wrong"]) for m in M) + r"\\")
restab = (r"""\begin{center}\scriptsize
\captionof{table}{Real retraction and refutation chains: current-status accuracy (Cur.) and, after one hypothetical retraction or correction, the share of the 20 balanced probes per model answered right, ``undetermined'' (Und.) and confidently wrong (Wr.), \%.}
\label{tab:real}
\setlength{\tabcolsep}{3pt}
\rowcolors{3}{gray!8}{white}
\begin{tabular}{l cccc c cccc c cccc}
\toprule
\rowcolor{gray!25}
& \multicolumn{4}{c}{\textbf{Super}} && \multicolumn{4}{c}{\textbf{Ultra}} && \multicolumn{4}{c}{\textbf{MiniMax}}\\
\rowcolor{gray!25}
\textbf{Memory} & Cur. & Right & Und. & Wr. && Cur. & Right & Und. & Wr. && Cur. & Right & Und. & Wr.\\
\midrule
""" + "\n".join(_rr) + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{center}
""")
app = app + restab
json.dump(dict(para=para, app=app, abs=abs_, contrib=contrib), open(os.path.join(HERE, "results", "real.json"), "w"), indent=1)
print(para)
