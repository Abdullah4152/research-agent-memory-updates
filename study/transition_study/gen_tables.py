"""LaTeX for the counterfactual main table (tab:main) from results/panel.json. Writes results/tab_main.tex."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, "results", "panel.json")))
PANEL = [("nvidia/nemotron-3.5-super-vl-120b-a12b", "Nemotron-3.5-Super-120B"),
         ("nvidia/nemotron-3-ultra-550b-a55b", "Nemotron-3-Ultra-550B"),
         ("minimaxai/minimax-m3.1-flash", "MiniMax-M3.1")]
ROWS = [("full", "Full transcript"), ("rag", "Rag (BM25, top 3)"), ("summary", "Summary"), ("facts", "Fact list"),
        ("verdict", "Verdict"), ("ledger", "Ledger"), None,
        ("mem0", "Mem0"), ("letta", "Letta"), ("notes", "Notes file"), None,
        ("oracle", "Oracle state"), ("none", "No memory")]


def cell(arm, m):
    s = P.get(arm, {}).get(m)
    if not s:
        return "-- & -- & -- & --"
    ci = s["bal_ci"]
    return "%.0f & %.0f [%.0f, %.0f] & %.0f & %.0f" % (s["cur"], s["bal"], ci[0], ci[1], s["bal_nc"], s["abst"])


lines = []
have_sys = any(P.get(a, {}).get("worlds") for a in ("mem0", "letta", "notes"))
for r in ROWS:
    if r is None:
        if lines and lines[-1] != "\\midrule":
            lines.append("\\midrule")
        continue
    arm, name = r
    if arm in ("mem0", "letta", "notes") and not have_sys:
        continue
    w = P.get(arm, {}).get("worlds", 0)
    if not w:
        continue
    lines.append("%s (%d) & " % (name, w) + " && ".join(cell(arm, m) for m, _ in PANEL) + "\\\\")

head = " && ".join("\\multicolumn{4}{c}{\\textbf{%s}}" % n for _, n in PANEL)
sub = " && ".join("\\textbf{Cur.} & \\textbf{Bal.} & \\textbf{NC} & \\textbf{Abst.}" for _ in PANEL)
tex = r"""\begin{table*}[t]
\vspace{-0.2cm}
\caption{Counterfactual probes, one per call, on stored memories (\%). Every arm runs on the same three models; the number after each memory is how many worlds every model completed for it, and only those worlds are scored. Cur.: current status of the probed cell. Bal.: balanced accuracy over status-changing and status-preserving events, abstention scored wrong, with 95\% world-clustered intervals; never changing scores 50. NC: the same with abstention scored as no change. Abst.: share answered ``undetermined''.}
\label{tab:main}
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\rowcolors{3}{gray!8}{white}
\begin{tabular}{l rrrr c rrrr c rrrr}
\toprule
\rowcolor{gray!25}
& """ + head + r"""\\
\rowcolor{gray!25}
\textbf{Memory (worlds)} & """ + sub + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{table*}
"""
open(os.path.join(HERE, "results", "tab_main.tex"), "w", encoding="utf8").write(tex)
print(tex)


# ---- Appendix: batched protocol on the panel (results/final_panel.json) -> results/app_batched.tex
F = json.load(open(os.path.join(HERE, "results", "final_panel.json")))
pm = F["per_model"]
DES = [("full", "Full"), ("rag", "Rag"), ("summary", "Summary"), ("facts", "Facts"), ("verdict", "Verdict"), ("ledger", "Ledger")]
blines = []
for d, name in DES:
    blines.append(name + " & " + " && ".join("%.1f & %.1f & %.1f & %.1f" % tuple(pm[m][d][k] for k in ("support", "cf", "edit", "stable")) for m, _ in PANEL) + "\\\\")
f2, f3 = F["F2_ledger_minus_verdict"], F["F3"]
tau = F["F1_tau_vs_cf"]
app = (r"""\begin{addblock}
\begin{center}
\captionof{table}{Batched protocol on the same three models and 12 worlds: all probes of a world in one call, with no ``undetermined'' option and unresolved calls scored as wrong. CF is plain accuracy, in which never changing scores up to 50. Supp.: exact live support sets at the end of the history. Edit and Stab.: warranted changes made exactly, and unchanged cells left alone, between consecutive state reports.}
\label{tab:batched}
\scriptsize
\rowcolors{3}{gray!8}{white}
\begin{tabular}{l rrrr c rrrr c rrrr}
\toprule
\rowcolor{gray!25}
& """ + " && ".join(r"\multicolumn{4}{c}{\textbf{%s}}" % n for _, n in PANEL) + r"""\\
\rowcolor{gray!25}
& """ + " && ".join("Supp. & CF & Edit & Stab." for _ in PANEL) + r"""\\
\midrule
""" + "\n".join(blines) + r"""
\bottomrule
\end{tabular}
\rowcolors{2}{white}{white}
\end{center}
\textbf{Batched falsifier statistics.} Ledger minus verdict on CF is %.1f points [%.1f, %.1f] over the three models. F3: among correct current statuses, CF accuracy is %.1f\%% with a correct support set and %.1f\%% without one (difference %.1f [%.1f, %.1f]; %d and %d cells). Kendall's $\tau$ between support accuracy and CF across designs is %s. Unresolved calls are mostly empty replies after the 6,000-token output limit was spent on reasoning; they are scored as wrong and concentrate in the full transcript (%s calls), which is why the batched \textsc{Full} column is low while the same memory reaches %s\%% one probe per call (Table~\ref{tab:main}). This is the reason the main study asks one probe per call.
\end{addblock}
""") % (f2["cf"][0], f2["cf"][1], f2["cf"][2], f3["with_support"], f3["without"], f3["diff"], f3["ci"][0], f3["ci"][1], f3["n"][0], f3["n"][1],
       ", ".join("%.2f for %s" % (tau[m]["support"], n) for m, n in PANEL),
       ", ".join("%d for %s" % (F["unresolved"].get(m + "|full", 0), n) for m, n in PANEL),
       "--".join("%.0f" % v for v in sorted({min(P["full"][m]["bal"] for m, _ in PANEL), max(P["full"][m]["bal"] for m, _ in PANEL)})))
open(os.path.join(HERE, "results", "app_batched.tex"), "w", encoding="utf8").write(app)
print(app[-700:])
