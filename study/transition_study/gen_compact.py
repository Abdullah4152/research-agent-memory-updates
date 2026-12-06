"""Main-text table: current-status accuracy vs balanced accuracy after one hypothetical event, per model, every memory.
Deployed designs appear only when complete on all three models. -> results/tab_compact.tex"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, "results", "panel.json")))
T3 = json.load(open(os.path.join(HERE, "results", "threeway.json")))
M = [("nvidia/nemotron-3.5-super-vl-120b-a12b", "Nemotron-3.5-Super"), ("nvidia/nemotron-3-ultra-550b-a55b", "Nemotron-3-Ultra"),
     ("minimaxai/minimax-m3.1-flash", "MiniMax-M3.1")]
ROWS = [("full", r"Transcript (\textsc{Full})"), ("summary", r"Prose summary (\textsc{Summary})"), ("ledger", r"Source ledger (\textsc{Ledger})"),
        ("facts", r"Fact list, neutral prompt (\textsc{Facts})"), ("rag", r"BM25 over sessions (\textsc{Rag})")]
SYS = [("letta", "Letta (re-impl.)"), ("notes", "Notes file (re-impl.)"), ("mem0", "Mem0 (re-impl.)")]
if all(P.get(a, {}).get("worlds") for a, _ in SYS):
    ROWS += SYS
ROWS += [("verdict", r"Conclusions only (\textsc{Verdict})"), ("oracle", "Oracle: true state"), ("none", "No memory")]


def cell(a, m):
    c, b = P[a][m]["cur"], P[a][m]["bal"]
    t = T3[a][m]["all"]
    v = ["%.0f" % c, "%.0f" % b, "%.0f" % t["abst"], "%.0f" % t["wrong"]]
    if 70 <= round(c) <= 90 and a not in ("verdict", "oracle", "none"):
        v = [r"\cellcolor{yellow!25}" + x for x in v]
    return " & ".join(v)


lines = [r"%s & %d & " % (n, P[a]["worlds"]) + " && ".join(cell(a, m) for m, _ in M) + r"\\" for a, n in ROWS]
mid = [i for i, (a, _) in enumerate(ROWS) if a in ("letta", "verdict")]
for i in sorted(mid, reverse=True):
    lines.insert(i, r"\midrule")
tex = (r"""\begin{table*}[t]
\caption{Current-status accuracy (Cur.) and, after one hypothetical retraction or correction, the share of probes answered right (Right), ``undetermined'' (Und.) and confidently wrong (Wr.), \%, one probe per call. Probes are balanced between status-changing and status-preserving events, so Right is balanced accuracy and a memory that never updates gets 50 right. W: worlds completed by all three models. Shaded: memories at 70--90\% current status, which a current-status benchmark would rank as comparable. World-clustered 95\% intervals are in Table~\ref{tab:main}.}
\label{tab:compact}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lc cccc c cccc c cccc}
\toprule
& & """ + " && ".join(r"\multicolumn{4}{c}{\textbf{%s}}" % n for _, n in M) + r"""\\
\cmidrule(lr){3-6}\cmidrule(lr){8-11}\cmidrule(lr){13-16}
\textbf{Memory} & \textbf{W} & """ + " && ".join(r"Cur. & Right & Und. & Wr." for _ in M) + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\vspace{-0.3cm}
\end{table*}""")
open(os.path.join(HERE, "results", "tab_compact.tex"), "w", encoding="utf8").write(tex)
print(tex)
