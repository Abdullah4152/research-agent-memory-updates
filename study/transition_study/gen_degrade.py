"""Controlled-loss ledger table (tab:degrade) on the three-model panel from results/aux_panel.json -> results/tab_degrade.tex"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "results", "aux_panel.json")))
M = [("nvidia/nemotron-3.5-super-vl-120b-a12b", "Super"), ("nvidia/nemotron-3-ultra-550b-a55b", "Ultra"), ("minimaxai/minimax-m3.1-flash", "MiniMax")]
ROWS = [("exact", "None (exact ledger)"), ("dups_counted", "Duplicates counted"), ("retracted_kept", "Retracted sources kept"),
        ("one_source_per_side", "One source per side"), ("conditions_merged", "Conditions merged"), ("status_only", "Status only")]
DG, DI = A["degrade"], A["degrade_ideal"]
w = min(DG[k]["worlds"] for k, _ in ROWS)
if not w:
    sys.exit("degrade arm incomplete on the panel")
lines = []
for k, name in ROWS:
    ideal = DI[k][M[0][0]]["bal"]
    lines.append("%s & %.1f & " % (name, ideal) + " && ".join("%.1f & %.0f" % (DG[k][m]["bal"], DG[k][m]["abst"]) for m, _ in M) + r"\\")
tex = (r"""\begin{table}[h]
\vspace{-0.2cm}
\caption{Ledgers built from true sources with one controlled loss each, read by each model (%d worlds, balanced accuracy \%%). Ideal: a reader that applies the policy to the listed sources after the event and abstains when the probed source is absent; it does not depend on the model. When a loss removes the probed source itself (one source per side), the ideal reader abstains while a model can still guess the status from what remains, so that row can exceed the ideal; the exact, duplicates-counted and retracted-kept rows match it, and with conditions merged Super and Ultra abstain on every probe. Abst.: share answered ``undetermined''.}
\label{tab:degrade}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\rowcolors{3}{gray!8}{white}
\begin{tabular}{lc rr c rr c rr}
\toprule
\rowcolor{gray!25}
& & """ % w + " && ".join(r"\multicolumn{2}{c}{\textbf{%s}}" % n for _, n in M) + r"""\\
\rowcolor{gray!25}
\textbf{Loss} & \textbf{Ideal} & """ + " && ".join(r"\textbf{Bal.} & \textbf{Abst.}" for _ in M) + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{table}""")
open(os.path.join(HERE, "results", "tab_degrade.tex"), "w", encoding="utf8").write(tex)
print(tex)
