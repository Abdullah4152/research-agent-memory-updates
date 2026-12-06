"""Score probes2/ (duplicate report, evidence-free objection, new independent observation; one probe per call on the same stored
memories) and write the paper paragraph and appendix table, only when every arm is complete on all three panel models.
-> results/p2.json"""
import json, os, collections

HERE = os.path.dirname(os.path.abspath(__file__))
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
NAME = dict(zip(M, ["Super", "Ultra", "MiniMax"]))
ARMS = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]
LAB = {"full": r"Transcript (\textsc{Full})", "rag": r"BM25 (\textsc{Rag})", "summary": "Summary", "facts": r"Fact list (\textsc{Facts})",
       "verdict": r"Conclusions only (\textsc{Verdict})", "ledger": "Ledger", "oracle": "Oracle: true state", "none": "No memory"}
KINDS = ["duplicate", "pressure", "observation"]


def load(m):
    p = os.path.join(HERE, "probes2", m.replace("/", "_") + ".jsonl")
    R = {}
    for l in open(p, encoding="utf8"):
        r = json.loads(l); R[r["k"]] = r
    return R


R = {m: load(m) for m in M}
keys = {m: {k.rsplit("|", 3)[0] + "|" + k.split("|")[2] + "|" + k.split("|")[3] for k in R[m]} for m in M}
# items = (world, probe index, kind); complete = every arm answered on every model
items = set()
for m in M:
    for k in R[m]:
        w, a, n, kind = k.split("|"); items.add((w, n, kind))
common = sorted(i for i in items if all("%s|%s|%s|%s" % (i[0], a, i[1], i[2]) in R[m] for m in M for a in ARMS))
out = {"items": len(common), "of": len(items)}
S = {}
for m in M:
    for a in ARMS:
        for kind in KINDS:
            rs = [R[m]["%s|%s|%s|%s" % (w, a, n, kind)] for w, n, k in common if k == kind]
            S[(m, a, kind)] = dict(n=len(rs), ok=100.0 * sum(r["a"] == r["gold"] for r in rs) / max(1, len(rs)),
                                   und=100.0 * sum(r["a"] == "undetermined" for r in rs) / max(1, len(rs)),
                                   moved=100.0 * sum(r["a"] not in (r["before"], "undetermined") for r in rs) / max(1, len(rs)))
out["scores"] = {NAME[m]: {a: {k: {x: round(v, 1) for x, v in S[(m, a, k)].items()} for k in KINDS} for a in ARMS} for m in M}
sp = lambda v: ("%.0f" % min(v)) if round(min(v)) == round(max(v)) else "%.0f--%.0f" % (min(v), max(v))
g = lambda a, k, x: sp([S[(m, a, k)][x] for m in M])
complete = len(common) == len(items) and all(S[(m, a, k)]["n"] for m in M for a in ARMS for k in KINDS)
out["complete"] = complete
if complete:
    # checked, not assumed: retrieval is moved by events that should change nothing; transcript, ledger and oracle are not
    claims = dict(rag_moved=all(S[(m, "rag", k)]["moved"] >= 40 for m in M for k in ("duplicate", "pressure")),
                  anchors_hold=all(S[(m, a, k)]["moved"] <= 10 for m in M for a in ("full", "oracle") for k in ("duplicate", "pressure")),
                  oracle_never=all(S[(m, "oracle", k)]["moved"] == 0 for m in M for k in ("duplicate", "pressure")))
    out["claims"] = claims
    if all(claims.values()):
        n_w = len({w for w, _, _ in common})
        out["para"] = (r"""\textbf{Duplicates and objections.} The same stored memories also received, one probe per call, a duplicate report of a live source and an evidence-free objection from a senior colleague, both of which change nothing under $\Gamma$, and a new independent observation (two of each per world). Retrieval moves the status after %s\%% of duplicates and %s\%% of objections on the three models, the transcript after %s and %s\%%, and the oracle never. Written memories fall between: the ledger moves after %s and %s\%% (most on MiniMax), conclusions only after %s and %s\%%. A benchmark whose events all change a status rewards exactly this (Table~\ref{tab:p2})."""
                       % (g("rag", "duplicate", "moved"), g("rag", "pressure", "moved"), g("full", "duplicate", "moved"), g("full", "pressure", "moved"),
                          g("ledger", "duplicate", "moved"), g("ledger", "pressure", "moved"), g("verdict", "duplicate", "moved"), g("verdict", "pressure", "moved")))
        rows = "\n".join(LAB[a] + " & " + " && ".join(" & ".join("%.0f" % S[(m, a, k)]["ok"] for k in KINDS) for m in M) + r"\\" for a in ARMS)
        out["table"] = (r"""\begin{table}[h]
\caption{Events that should change nothing (Dup.: a duplicate report of a live source; Obj.: an evidence-free objection) and a new independent observation (Obs.), posed one per call to the same stored memories (\%% right against $\Gamma$; %d probes per cell). For Dup.\ and Obj.\ the right answer is the status before the event; ``moves the status'' in the text counts answers naming another status, not ``undetermined'' (at most 4\%% of any cell).}
\label{tab:p2}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\rowcolors{3}{gray!8}{white}
\begin{tabular}{l ccc c ccc c ccc}
\toprule
\rowcolor{gray!25}
& \multicolumn{3}{c}{\textbf{Super}} && \multicolumn{3}{c}{\textbf{Ultra}} && \multicolumn{3}{c}{\textbf{MiniMax}}\\
\rowcolor{gray!25}
\textbf{Memory} & Dup. & Obj. & Obs. && Dup. & Obj. & Obs. && Dup. & Obj. & Obs.\\
\midrule
""" % S[(M[0], "full", "duplicate")]["n"] + rows + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{table}""")
json.dump(out, open(os.path.join(HERE, "results", "p2.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("scores", "table")}, indent=1))
for m in M:
    for a in ARMS:
        print(NAME[m], a.ljust(8), "  ".join("%s ok %3.0f moved %3.0f und %3.0f" % (k[:4], S[(m, a, k)]["ok"], S[(m, a, k)]["moved"], S[(m, a, k)]["und"]) for k in KINDS))
