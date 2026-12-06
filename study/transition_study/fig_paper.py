"""The paper's two figures, each one row of four panels of one chart type, in one palette (one colour per model).

fig_main.pdf  (main text)  current-status accuracy vs accuracy after one hypothetical event, per memory:
    a main study   b histories past the reading window   c eight write prompts at 1,000 characters   d real retraction chains
fig_dots.pdf  (appendix)   dot plots:
    a the 21 pairs current status does not separate   b events that should change nothing
    c asking for the support vs the probes             d how often the two measures disagree
Every number is read from results/*.json.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FIG_OUT", os.path.join(H, "..", "..", "paper", "figures"))
J = lambda f: json.load(open(os.path.join(H, "results", f), encoding="utf8"))

IDS = {"Super": "nvidia/nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia/nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai/minimax-m3.1-flash"}
COL = {"Super": "#257de0", "Ultra": "#f47230", "MiniMax": "#00b894"}      # validated categorical palette, fixed order
MK = {"Super": "o", "Ultra": "s", "MiniMax": "^"}
INK, GRID, BAND = "#222222", "#e8e8e8", "#f1f1f1"
NAME = {"full": "transcript", "rag": "retrieval", "summary": "summary", "facts": "fact list", "verdict": "conclusions only",
        "ledger": "ledger", "letta": "Letta", "notes": "notes file", "oracle": "oracle", "none": "no memory"}

plt.rcParams.update({"font.size": 6.5, "font.family": "serif", "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "axes.titlesize": 6.8,
                     "axes.edgecolor": "#555555", "legend.fontsize": 6.5})


def tidy(ax, grid="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def letter(ax, s, x=-0.02):
    ax.text(x, 1.10, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", family="sans-serif", ha="right", va="bottom")


def legend_models(fig, extra=(), y=1.04):
    h = [Line2D([], [], ls="", marker=MK[m], color=COL[m], mec="white", ms=5, label=m) for m in IDS] + list(extra)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(h), frameon=False, handletextpad=0.3, columnspacing=1.4)


def sep(ci):
    return ci[0] > 0 or ci[1] < 0


# ---------------------------------------------------------------- main-text figure: one chart type, four panels
def scatter(ax, pts, title, labels=()):
    ax.axvspan(70, 90, color=BAND, lw=0, zorder=0)
    for m, x, y, ync in pts:
        ax.plot([x, x], [y, ync], color=COL[m], lw=0.7, alpha=0.5, zorder=2)
        ax.scatter([x], [ync], s=9, facecolors="white", edgecolors=COL[m], linewidths=0.6, marker=MK[m], zorder=3)
        ax.scatter([x], [y], s=15, c=COL[m], marker=MK[m], edgecolors="white", linewidths=0.4, zorder=4)
    for (x, y, txt, dx, dy, ha) in labels:
        ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=5.6, color=INK)
    ax.set_xlim(20, 103); ax.set_ylim(-5, 105)
    ax.set_xticks([20, 40, 60, 80, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title(title, loc="left", pad=3)
    tidy(ax)


def fig_main():
    P = J("panel.json"); LG = J("lastexp.json")["long"]; X = J("newexp.json")
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 1.95), sharey=True)
    D = ["full", "rag", "summary", "facts", "verdict", "ledger", "letta", "notes"]
    pts = [(m, P[a][IDS[m]]["cur"], P[a][IDS[m]]["bal"], P[a][IDS[m]]["bal_nc"]) for a in D for m in IDS if IDS[m] in P[a]]
    f = P["facts"][IDS["Super"]]; v = P["verdict"][IDS["Ultra"]]; r = P["rag"][IDS["Super"]]
    scatter(axs[0], pts, "Main study (66k characters)",
            [(f["cur"], f["bal"], "fact list (Super)", 4, 0, "left"), (v["cur"], v["bal"], "conclusions only", -4, 0, "right"),
             (r["cur"], r["bal"], "retrieval", -5, 0, "right")])
    D6 = ["full", "rag", "summary", "facts", "verdict", "ledger"]
    pts = [(m, LG[m]["arms"][a]["cur"], LG[m]["arms"][a]["bal"], LG[m]["arms"][a]["bal_nc"]) for a in D6 for m in IDS]
    t = LG["Super"]["arms"]["full"]; f = LG["Super"]["arms"]["facts"]
    scatter(axs[1], pts, "Past the reading window (640k)",
            [(t["cur"], t["bal"], "transcript (Super)", -5, 0, "right"), (f["cur"], f["bal"], "fact list (Super)", 0, 9, "center")])
    S = X["sweep"]
    pts = [(k.split("|")[2], v["cur"], v["bal"], v["bal_nc"]) for k, v in S.items() if k.startswith("1000|") and k.split("|")[1] != "transcript"]
    scatter(axs[2], pts, "Write prompts, 1,000 chars")
    R = X["real"]
    pts = [(k.split("|")[2], v["cur"], v["bal"], v["bal_nc"]) for k, v in R.items() if k.startswith("4000|") and k.split("|")[1] in D6]
    scatter(axs[3], pts, "Real retraction chains")
    for i, ax in enumerate(axs):
        ax.set_title(r"$\mathbf{%s}$  " % "abcd"[i] + ax.get_title(loc="left"), loc="left", pad=3)
        ax.set_xlabel("Current-status accuracy (%)")
    axs[0].set_ylabel("Accuracy after one event (%)")
    legend_models(fig, [Line2D([], [], ls="", marker="o", mfc="white", mec="#777777", ms=4, label="“undetermined” as no change"),
                        plt.Rectangle((0, 0), 1, 1, fc=BAND, ec="none", label="70–90% current status")], y=1.13)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(os.path.join(OUT, "fig_main.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig_main.png"), bbox_inches="tight", dpi=220)


# ---------------------------------------------------------------- appendix figure: one chart type (dot plot), four panels
PROMPT = {"core": "core memory", "extract": "extract-update", "saved": "saved memories", "notesmd": "NOTES.md",
          "bullets": "bullet log", "notebook": "notebook", "summary": "summary", "facts": "fact list"}


def rowaxis(ax, labels, xlim, xlabel, title, zero=False):
    n = len(labels)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels[::-1], fontsize=5.8)
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(*xlim)
    if zero:
        ax.axvline(0, color="#888888", lw=0.5, zorder=1)
    ax.set_xlabel(xlabel); ax.set_title(title, loc="left", pad=4)
    tidy(ax, "x"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)


def off(j):
    return (j - 1) * 0.24      # Super above, Ultra centre, MiniMax below


def fig_dots():
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.15), gridspec_kw={"width_ratios": [1, 1.15, 1, 1]})
    # a: events that should change nothing, mean of duplicates and objections
    S = J("p2.json")["scores"]
    arms = ["full", "summary", "facts", "verdict", "ledger", "rag", "none"]
    ax = axs[0]
    for i, a in enumerate(arms):
        y = len(arms) - 1 - i
        for j, m in enumerate(IDS):
            v = (S[m][a]["duplicate"]["ok"] + S[m][a]["pressure"]["ok"]) / 2
            ax.scatter([v], [y + off(j)], s=13, marker=MK[m], c=COL[m], edgecolors="white", linewidths=0.4, zorder=3)
    rowaxis(ax, [NAME[a] for a in arms], (-3, 103), "% right", r"$\mathbf{a}$  Events that change nothing")

    # b: support question (colour, 95% interval) vs probes (grey) on the 10 tied pairs; transcript pairs are left out
    Q = [r for r in J("supq.json")["rows"] if r["covered"] and "full" not in (r["a"], r["b"])]
    ax = axs[1]; n = len(Q)
    for i, r in enumerate(Q):
        y = n - 1 - i; m = r["model"]
        ax.plot(r["ci"], [y, y], color=COL[m], lw=1.1, alpha=0.9 if r["sup_sep"] else 0.35, solid_capstyle="round", zorder=2)
        ax.scatter([r["dsup"]], [y], s=13, marker=MK[m], c=COL[m] if r["sup_sep"] else "white", edgecolors=COL[m], linewidths=0.6, zorder=3)
        ax.scatter([r["dbal"]], [y], s=9, c="#7a7a7a", marker="D", edgecolors="white", linewidths=0.3, zorder=4)
    rowaxis(ax, ["%s: %s / %s" % (r["model"][0], NAME[r["a"]], NAME[r["b"]]) for r in Q], (-90, 90),
            "Difference (points)", r"$\mathbf{b}$  Support question vs probes", zero=True)

    # c: eight write prompts at 4,000 characters: current status (grey) and probes (colour)
    X = J("newexp.json")["sweep"]
    order = ["notebook", "summary", "core", "extract", "saved", "notesmd", "bullets", "facts"]
    ax = axs[2]
    for i, v in enumerate(order):
        y = len(order) - 1 - i
        for j, m in enumerate(IDS):
            r = X["4000|%s|%s" % (v, m)]; yy = y + off(j)
            ax.plot([r["cur"], r["bal"]], [yy, yy], color="#cfcfcf", lw=0.6, zorder=1)
            ax.scatter([r["cur"]], [yy], s=6, c="#9a9a9a", zorder=2)
            ax.scatter([r["bal"]], [yy], s=13, marker=MK[m], c=COL[m], edgecolors="white", linewidths=0.4, zorder=3)
    rowaxis(ax, [PROMPT[v] for v in order], (-3, 103), "% right", r"$\mathbf{c}$  Write prompts, 4,000 chars")

    # d: share of same-model pairs on which the two measures disagree (separated by one only, or in opposite directions)
    PA = J("pairs.json")["pairs"]; LG = J("lastexp.json")["long"]; XN = J("newexp.json")
    def dis(P, kc, kb):
        d = 0
        for p in P:
            c, b = sep(kc(p)), sep(kb(p))
            if c != b or (c and b and (kc(p, 1) > 0) != (kb(p, 1) > 0)):
                d += 1
        return 100.0 * d / len(P), d, len(P)
    main = lambda k: (lambda p, v=0: (p["dcur"] if v else p["ci"]["cur"]) if k == "cur" else ((p["dbal"] if k == "bal" else p["dnc"]) if v else p["ci"][k]))
    new = lambda k: (lambda p, v=0: p[k] if v else p[k + "_ci"])
    LP = [dict(p) for m in IDS for p in LG[m]["pairs"]]
    studies = [("main study", PA, main), ("past the window", LP, main),
               ("prompts, 1,000 chars", [p for p in XN["sweep_pairs"] if p["cap"] == 1000], new),
               ("prompts, 4,000 chars", [p for p in XN["sweep_pairs"] if p["cap"] == 4000], new),
               ("real chains", [p for p in XN["real_pairs"] if p["cap"] == 4000], new)]
    ax = axs[3]; n = len(studies)
    for i, (lab, P, g) in enumerate(studies):
        y = n - 1 - i
        s, ds, N = dis(P, g("cur"), g("bal"))
        nc, dn, _ = dis(P, g("cur"), g("bal_nc"))
        ax.plot([nc, s], [y, y], color="#bbbbbb", lw=1.0, zorder=1)
        ax.scatter([nc], [y], s=12, facecolors="white", edgecolors="#555555", lw=0.6, zorder=3)
        ax.scatter([s], [y], s=13, c="#555555", zorder=3)
        txt = "%d of %d" % (ds, N) if ds == dn else "%d–%d of %d" % (min(ds, dn), max(ds, dn), N)
        ax.text(max(s, nc) + 4.5, y, txt, va="center", fontsize=5.5, color=INK)
    rowaxis(ax, [s[0] for s in studies], (0, 62), "% of same-model pairs", r"$\mathbf{d}$  Measures disagree")

    legend_models(fig, [Line2D([], [], ls="", marker="o", color="#9a9a9a", ms=3.5, label="current status (c)"),
                        Line2D([], [], ls="", marker="D", color="#7a7a7a", ms=3.2, label="probes (b)"),
                        Line2D([], [], ls="", marker="o", color="#555555", ms=4, label="strict (d)"),
                        Line2D([], [], ls="", marker="o", mfc="white", mec="#555555", ms=4, label="no change (d)")], y=1.12)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    fig.savefig(os.path.join(OUT, "fig_dots.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig_dots.png"), bbox_inches="tight", dpi=220)


if __name__ == "__main__":
    fig_main(); fig_dots()
    print("saved fig_main and fig_dots to", os.path.abspath(OUT))
