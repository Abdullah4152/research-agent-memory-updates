"""Score the LongMemEval knowledge-update probes (lme.py) and write the paper paragraph, abstract sentence and appendix table,
only when every design is complete on all three panel models for the same items. -> results/lme.json"""
import json, os, collections
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
NAME = dict(zip(M, ["Super", "Ultra", "MiniMax"]))
D = ["full", "summary", "facts", "mem0", "history", "oracle", "none"]
LAB = {"full": "Transcript", "summary": "Prose summary", "facts": "Fact list, neutral prompt", "mem0": "Mem0 (re-impl.)",
       "history": "History list (keeps superseded values)", "oracle": "Oracle: both values", "none": "No memory"}
V = {}
for l in open(os.path.join(HERE, "lme", "values.jsonl"), encoding="utf8"):
    r = json.loads(l); V[r["k"]] = r
ITEMS = sorted(k for k, r in V.items() if r.get("old") and r.get("new"))


def load(m):
    R = {}
    p = os.path.join(HERE, "lme", m.replace("/", "_") + ".probes.jsonl")
    if os.path.exists(p):
        for l in open(p, encoding="utf8"):
            r = json.loads(l); R[r["k"]] = r["cls"]
    return R


P = {m: load(m) for m in M}
common = [i for i in ITEMS if all("%s|%s|%s" % (i, d, q) in P[m] for m in M for d in D for q in ("cur", "chg", "same"))]
out = {"items": len(common), "of": len(ITEMS), "per_model_items": {NAME[m]: sum(all("%s|%s|%s" % (i, d, q) in P[m] for d in D for q in ("cur", "chg", "same")) for i in ITEMS) for m in M}}
S = {}
for m in M:
    for d in D:
        c = collections.Counter()
        for i in common:
            c["cur_ok"] += P[m]["%s|%s|cur" % (i, d)] == "new"
            c["chg_ok"] += P[m]["%s|%s|chg" % (i, d)] == "old"
            c["same_ok"] += P[m]["%s|%s|same" % (i, d)] == "new"
            for q in ("chg", "same"):
                k = P[m]["%s|%s|%s" % (i, d, q)]
                c["und"] += k == "und"; c["unres"] += k == "unres"
                c["wrong"] += (q == "chg" and k == "new") or (q == "same" and k == "old")
        n = max(1, len(common))
        S[(m, d)] = dict(cur=100.0 * c["cur_ok"] / n, chg=100.0 * c["chg_ok"] / n, same=100.0 * c["same_ok"] / n,
                         bal=50.0 * (c["chg_ok"] + c["same_ok"]) / n, und=50.0 * c["und"] / n, wrong=50.0 * c["wrong"] / n, unres=50.0 * c["unres"] / n)
out["scores"] = {NAME[m]: {d: {k: round(v, 1) for k, v in S[(m, d)].items()} for d in D} for m in M}

sp = lambda v: ("%.0f" % min(v)) if round(min(v)) == round(max(v)) else "%.0f--%.0f" % (min(v), max(v))
if common and len(common) >= len(ITEMS) - 3:
    mem = ["full", "summary", "facts", "mem0", "history"]
    tau = {m: kendalltau([S[(m, d)]["cur"] for d in mem], [S[(m, d)]["bal"] for d in mem])[0] for m in M}
    g = lambda d, k: sp([S[(m, d)][k] for m in M])
    out["tau_cur_bal"] = {NAME[m]: round(tau[m], 2) for m in M}
    # the claims below are checked, not assumed: the paragraph is written only if they hold on every model
    gap = [abs(S[(m, "facts")]["cur"] - S[(m, "history")]["cur"]) for m in M]
    claims = dict(close_on_lme=max(gap) <= 15,
                  facts_lose_earlier=all(S[(m, "facts")]["chg"] <= 25 for m in M),
                  history_keeps_it=all(S[(m, "history")]["chg"] >= 70 for m in M),
                  oracle_ok=all(S[(m, "oracle")]["bal"] >= 85 for m in M))
    out["claims"] = claims
    if all(claims.values()):
        out["para"] = (
            r"""\textbf{The same probes on a public benchmark.} The test needs no new histories. We added two probes to each of LongMemEval's knowledge-update questions \citep{wu2025longmemeval} whose earlier and updated values can be matched as strings (%d of 78; oracle split, evidence sessions only). A status-changing probe says the user's most recent update was a mistake, so the earlier value is right; a status-preserving probe says something stated before the update was a mistake, so the update stands. Answers are matched to the two values without a judge. A neutral fact list and a list that keeps superseded values with dates are within %s points of each other on the benchmark's own question (%s vs %s\%% across the three models). After a retracted update, the first recovers the earlier value in %s\%% of cases and the second in %s\%%: told to ``add, update or delete facts'', the fact list overwrote the earlier value. The transcript scores %s\%% on the benchmark question and %s\%% on the status-changing probe; the oracle, given both values and the question, %s and %s\%% (some benchmark questions ask for a count the model will not assume is unchanged, so no arm reaches 100 there). LongMemEval's metric scores only the first question and cannot see the difference (Table~\ref{tab:lme}). These items test the non-monotone removal of a personal fact, not independence or scope, which need sources of different standing."""
            % (len(common), "%.0f" % max(gap), g("facts", "cur"), g("history", "cur"), g("facts", "chg"), g("history", "chg"),
               g("full", "cur"), g("full", "chg"), g("oracle", "cur"), g("oracle", "chg")))
        out["abs"] = (r"On LongMemEval's knowledge-update questions, a fact list and a list that keeps superseded values score alike (%s vs %s\%%), yet after a retracted update only the second recovers the earlier value (%s vs %s\%%)."
                      % (g("facts", "cur"), g("history", "cur"), g("facts", "chg"), g("history", "chg")))
        out["short"] = (r"""\textbf{A public benchmark.} The probes need no new histories. Added to %d LongMemEval knowledge-update questions, they separate a fact list from a list that keeps superseded values: the two score %s and %s\%% on the benchmark's own question, but recover the earlier value after a retracted update in %s and %s\%% of cases (Appendix~\ref{app:lme})."""
                        % (len(common), g("facts", "cur"), g("history", "cur"), g("facts", "chg"), g("history", "chg")))
    rows = "\n".join(LAB[d] + " & " + " && ".join("%.0f & %.0f & %.0f & %.0f & %.0f" % (S[(m, d)]["cur"], S[(m, d)]["chg"], S[(m, d)]["same"], S[(m, d)]["bal"], S[(m, d)]["unres"]) for m in M) + r"\\" for d in D)
    out["table"] = (r"""\begin{table*}[t]
\caption{LongMemEval knowledge-update questions with two added probes (%d items, oracle split, \%%, one probe per call). LME: the benchmark's own question (updated value right). Chg.: the most recent update is retracted (earlier value right). Same: a statement before the update is retracted (updated value right). Bal.: mean of Chg.\ and Same. Unr.: share of probe answers matching neither or both values; scored wrong.}
\label{tab:lme}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\rowcolors{3}{gray!8}{white}
\begin{tabular}{l ccccc c ccccc c ccccc}
\toprule
\rowcolor{gray!25}
& \multicolumn{5}{c}{\textbf{Super}} && \multicolumn{5}{c}{\textbf{Ultra}} && \multicolumn{5}{c}{\textbf{MiniMax}}\\
\rowcolor{gray!25}
\textbf{Memory} & LME & Chg. & Same & Bal. & Unr. && LME & Chg. & Same & Bal. & Unr. && LME & Chg. & Same & Bal. & Unr.\\
\midrule
""" % len(common) + rows + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{table*}
""")
json.dump(out, open(os.path.join(HERE, "results", "lme.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("table",)}, indent=1)[:4000])
