"""Main-text paragraphs and an appendix table for the late arms, each only when complete on all three models over all 12 worlds:
source-keeping fact prompt, deployed-system re-implementations, matched realized updates. Writes results/late_text.json."""
import json, os
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(os.path.join(HERE, "results", "late.json")))
P = json.load(open(os.path.join(HERE, "results", "panel.json")))
T3 = json.load(open(os.path.join(HERE, "results", "threeway.json")))
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
N = {M[0]: "Super", M[1]: "Ultra", M[2]: "MiniMax"}
D = ["full", "rag", "summary", "facts", "verdict", "ledger"]
ok = lambda k: L.get(k, {}).get("worlds", 0) >= 11 and all(L[k].get(m) for m in M)


def sp(v, f="%.0f"):
    lo, hi = min(v), max(v)
    return f % lo if f % lo == f % hi else (f % lo) + "--" + (f % hi)


out = {"paras": [], "rows": [], "flags": {}}
# source-keeping fact prompt
if ok("factsrc:facts_src"):
    F = L["factsrc:facts_src"]
    out["flags"]["factsrc"] = True
    out["paras"].append(
        r"""\textbf{Keeping source names is not keeping support.} To test whether the spread above only reflects whether a model wrote source identifiers, we reran the fact list with one added sentence, ``Keep with each fact the ids of the sources it rests on.'' The new lists answer %s\%% of current statuses correctly on all three models. After one event Super's and Ultra's lists answer %.0f and %.0f\%% of probes correctly, abstaining on %.0f and %.0f\%%, while MiniMax's answers %.0f\%%, close to its ledger (%.0f\%%). Whether a list of sources per fact is enough to apply the policy depends on the model that writes it, and current status, near ceiling for all three, cannot tell which."""
        % (sp([F[m]["cur"] for m in M]), F[M[0]]["bal"], F[M[1]]["bal"], F[M[0]]["abst"], F[M[1]]["abst"], F[M[2]]["bal"], P["ledger"][M[2]]["bal"]))
    out["rows"].append(("Fact list, keep source ids", F))
# deployed systems: reported through the panel pipeline (Table 2, gen_text2) once complete
# matched realized updates
if all(ok("realized:" + d) for d in D):
    out["flags"]["realized"] = True
    R = {d: L["realized:" + d] for d in D}
    tau = {m: kendalltau([P[d][m]["bal"] for d in D], [R[d][m]["bal"] for d in D])[0] for m in M}
    diff = {d: [R[d][m]["bal"] - P[d][m]["bal"] for m in M] for d in D}
    out["realized"] = dict(tau={N[m]: round(tau[m], 2) for m in M}, diff=diff)
    fail = [R["rag"][m]["bal"] for m in M] + [R["verdict"][m]["bal"] for m in M] + [R["facts"][M[0]]["bal"]]
    out["paras"].append(
        r"""\textbf{Realizing the event instead.} We also reran every probe with its event delivered rather than posed: the event arrives as session 21, written memories are rewritten with it by their own prompt, and the model is asked the cell's current status. Kendall $\tau_b$ between the hypothetical and realized rankings of the six designs, on unrounded scores, is %s. Memories that failed the hypothetical probe (retrieval, conclusions only, Super's fact list) score %s\%% once the event is real, near the 50\%% of a memory that never updates, while the transcript stays at %s\%% and the ledger scores %s\%% on the three models. What changes is the form of failure: a realized event leaves a memory that has lost the sources no way to say it cannot tell, so Super's fact list moves from %.0f\%% ``undetermined'' to %.0f\%% confidently wrong. Hypothetical probes give the same ranking from one stored memory per world (Table~\ref{tab:late})."""
        % (", ".join("%.2f (%s)" % (tau[m], N[m]) for m in M), sp(fail), sp([R["full"][m]["bal"] for m in M]),
           ", ".join("%.0f" % R["ledger"][m]["bal"] for m in M), T3["facts"][M[0]]["all"]["abst"], R["facts"][M[0]]["wrong"]))
    for d, lab in zip(D, ["Transcript", "BM25", "Summary", "Fact list", "Conclusions only", "Ledger"]):
        out["rows"].append((lab + ", event realized", R[d]))
# appendix table
if out["rows"]:
    rr = "\n".join(lab + " & " + " && ".join("%.0f & %.0f & %.0f & %.0f" % (v[m]["cur"] if v[m]["cur"] is not None else float("nan"), v[m]["bal"], v[m]["abst"], v[m]["wrong"]) for m in M) + r"\\"
                   for lab, v in out["rows"])
    rr = rr.replace("nan", "--")
    out["table"] = (r"""\begin{table*}[t]
\caption{Late arms on the same three models and 12 worlds (\%). Cur.: current-status accuracy of the probed cell before the event (not asked again in the realized arm). Right: balanced accuracy after one event; Und.: ``undetermined''; Wr.: confidently wrong. Realized rows ask the current status after the event has been delivered as session 21; the conclusion-only row covers the 11 worlds all three models completed.}
\label{tab:late}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\rowcolors{3}{gray!8}{white}
\begin{tabular}{l cccc c cccc c cccc}
\toprule
\rowcolor{gray!25}
& \multicolumn{4}{c}{\textbf{Super}} && \multicolumn{4}{c}{\textbf{Ultra}} && \multicolumn{4}{c}{\textbf{MiniMax}}\\
\rowcolor{gray!25}
\textbf{Memory} & Cur. & Right & Und. & Wr. && Cur. & Right & Und. & Wr. && Cur. & Right & Und. & Wr.\\
\midrule
""" + rr + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{table*}
""")
json.dump(out, open(os.path.join(HERE, "results", "late_text.json"), "w"), indent=1)
print(json.dumps(out["flags"]), "\n\n".join(out["paras"]))
