import os
"""Appendix figures (multi-panel) that replace nine tables.

Figure S1 (fig_claim1.pdf): where current status and the probes disagree.
  a  every memory, current status vs probes, main study (strict point, whisker to the no-change value)
  b  the same with histories longer than the reading window (640k characters)
  c  the 21 same-model pairs that current status does not separate: intervals on both measures
  d  which measure separates a pair, per study and scoring
Figure S2 (fig_memory.pdf): what the memories kept.
  a  duplicates, objections and new observations, per memory and model
  b  asking for the support vs the probes, on pairs current status does not separate
  c  eight write prompts at 1,000 characters (current status -> probes)
  d  the same at 4,000 characters
  e  crossed writer and reader of the fact lists
All numbers are read from results/*.json, the same files that generate the paper's text.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "..", "..", "paper", "figures")
J = lambda f: json.load(open(os.path.join(H, "results", f), encoding="utf8"))

IDS = {"Super": "nvidia/nemotron-3.5-super-vl-120b-a12b", "Ultra": "nvidia/nemotron-3-ultra-550b-a55b", "MiniMax": "minimaxai/minimax-m3.1-flash"}
COL = {"Super": "#257de0", "Ultra": "#f47230", "MiniMax": "#00b894"}
MK = {"Super": "o", "Ultra": "s", "MiniMax": "^"}
GREY = "#8a8a8a"
INK = "#222222"
NAME = {"full": "transcript", "rag": "retrieval", "summary": "summary", "facts": "fact list", "verdict": "conclusions only",
        "ledger": "ledger", "letta": "core memory", "notes": "notes file", "oracle": "oracle", "none": "no memory"}
DESIGNS = ["full", "rag", "summary", "facts", "verdict", "ledger", "letta", "notes"]

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "axes.titlesize": 7.5,
                     "legend.fontsize": 6.5, "axes.edgecolor": "#444444"})


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def letter(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", family="sans-serif")


def model_legend(ax, loc="lower left", extra=()):
    h = [Line2D([], [], ls="", marker=MK[m], color=COL[m], mec="white", ms=5, label=m) for m in IDS] + list(extra)
    ax.legend(handles=h, loc=loc, frameon=False, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)


def sep(ci):
    return ci[0] > 0 or ci[1] < 0


def cats(P, kc, kb):
    r = dict(both=0, cur=0, prb=0, none=0, rev=0)
    for p in P:
        c, q = sep(kc(p)), sep(kb(p))
        dc, db = kc(p, True), kb(p, True)
        if c and q and (dc > 0) != (db > 0):
            r["rev"] += 1
        elif c and q:
            r["both"] += 1
        elif c:
            r["cur"] += 1
        elif q:
            r["prb"] += 1
        else:
            r["none"] += 1
    return r


def scatter_panel(ax, pts, title):
    ax.axvspan(70, 90, color="#000000", alpha=0.05, lw=0, zorder=0)
    for m in IDS:
        for (x, y, ync, lab) in pts[m]:
            ax.plot([x, x], [y, ync], color=COL[m], lw=0.8, alpha=0.55, zorder=2)
            ax.scatter([x], [ync], s=12, facecolors="white", edgecolors=COL[m], linewidths=0.7, marker=MK[m], zorder=3)
            ax.scatter([x], [y], s=20, c=COL[m], marker=MK[m], edgecolors="white", linewidths=0.5, zorder=4)
    ax.set_xlim(35, 104); ax.set_ylim(-6, 106)
    ax.set_xlabel("Current-status accuracy (%)")
    ax.set_ylabel("Probe accuracy after one event (%)")
    ax.set_title(title, loc="left", pad=3)
    clean(ax, "both")


def fig_claim1():
    P = J("panel.json")
    fig = plt.figure(figsize=(6.9, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.08], height_ratios=[1, 1.12], wspace=0.42, hspace=0.42)

    # a: main study
    ax = fig.add_subplot(gs[0, 0])
    pts = {m: [(P[a][IDS[m]]["cur"], P[a][IDS[m]]["bal"], P[a][IDS[m]]["bal_nc"], a) for a in DESIGNS if IDS[m] in P[a]] for m in IDS}
    scatter_panel(ax, pts, "Main study (66,000 characters)")
    for a, m, dx, dy, ha in (("facts", "Super", 4, -1, "left"), ("verdict", "Ultra", -6, 0, "right"), ("rag", "Super", -5, 0, "right"),
                             ("ledger", "Super", -6, -6, "right")):
        x, y = P[a][IDS[m]]["cur"], P[a][IDS[m]]["bal"]
        ax.annotate(NAME[a] + ("" if a in ("verdict", "rag") else " (%s)" % m), (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=6, color=INK)
    model_legend(ax, "upper left", [Line2D([], [], ls="", marker="o", mfc="white", mec=GREY, ms=4, label="no-change scoring")])
    letter(ax, "a")

    # b: long histories
    ax = fig.add_subplot(gs[0, 1])
    LG = J("lastexp.json")["long"]
    pts = {m: [(LG[m]["arms"][a]["cur"], LG[m]["arms"][a]["bal"], LG[m]["arms"][a]["bal_nc"], a) for a in ("full", "rag", "summary", "facts", "verdict", "ledger")] for m in IDS}
    scatter_panel(ax, pts, "Histories past the reading window (640,000 characters)")
    for a, m, dx, dy, ha in (("full", "Super", -5, 0, "right"), ("facts", "Super", 5, 0, "left"), ("ledger", "Super", -14, 4, "right")):
        x, y = LG[m]["arms"][a]["cur"], LG[m]["arms"][a]["bal"]
        ax.annotate(NAME[a] + " (Super)", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6, color=INK)
    letter(ax, "b")

    # c: the pairs that current status does not separate
    ax = fig.add_subplot(gs[1, 0])
    PR = [p for p in J("pairs.json")["pairs"] if not sep(p["ci"]["cur"])]
    R25 = J("r25.json")
    eq = {(x[0], x[1], x[2]) for x in R25["tost"] if x[5] < 10}
    order = sorted(PR, key=lambda p: (list(IDS).index(p["model"]), -abs(p["dbal"])))
    for i, p in enumerate(order):
        y = len(order) - 1 - i
        c = p["ci"]["cur"]; b = p["ci"]["bal"]
        ax.plot(c, [y + 0.18] * 2, color=GREY, lw=2.2, solid_capstyle="round", zorder=2)
        ax.plot(b, [y - 0.18] * 2, color=COL[p["model"]], lw=2.2, solid_capstyle="round", zorder=2, alpha=0.9 if sep(b) else 0.35)
        ax.scatter([p["dnc"]], [y - 0.18], s=9, facecolors="white", edgecolors=COL[p["model"]], linewidths=0.6, zorder=3)
        lab = "%s: %s vs %s" % (p["model"], NAME[p["a"]], NAME[p["b"]])
        if (p["model"], p["a"], p["b"]) in eq:
            lab = "$\\equiv$ " + lab
        ax.text(-101, y, lab, ha="right", va="center", fontsize=5.6, color=INK)
    ax.axvline(0, color="#555555", lw=0.5)
    ax.set_xlim(-95, 95); ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_yticks([])
    ax.set_xlabel("Difference between the two memories (points, 95% interval)")
    ax.set_title("21 pairs current status does not separate", loc="left", pad=3)
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], color=GREY, lw=2.2, label="current status"),
                       Line2D([], [], color=INK, lw=2.2, label="probes (strict)"),
                       Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=3.5, label="probes (no change)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, handlelength=1.4, columnspacing=0.8)
    letter(ax, "c", dx=-0.83)

    # d: which measure separates a pair
    ax = fig.add_subplot(gs[1, 1])
    PA = J("pairs.json")["pairs"]
    g = lambda key: (lambda p, v=False: (p["dcur"] if v else p["ci"]["cur"]) if key == "cur" else (p["d" + ("bal" if key == "bal" else "nc")] if v else p["ci"][key]))
    rows = []
    rows.append(("Main study, strict", cats(PA, g("cur"), g("bal"))))
    h = R25["half"]; rows.append(("Main study, half credit", dict(both=h["both"] - h["rev"], cur=h["cur"], prb=h["prb"], none=h["none"], rev=h["rev"])))
    rows.append(("Main study, no change", cats(PA, g("cur"), g("bal_nc"))))
    LP = [dict(p, model=m) for m in IDS for p in LG[m]["pairs"]]
    rows.append(("Past the window, strict", cats(LP, g("cur"), g("bal"))))
    rows.append(("Past the window, no change", cats(LP, g("cur"), g("bal_nc"))))
    X = J("newexp.json")
    gx = lambda key: (lambda p, v=False: p[key] if v else p[key + "_ci"])
    for cap, nm in ((1000, "8 prompts, 1,000 chars"), (4000, "8 prompts, 4,000 chars")):
        S = [p for p in X["sweep_pairs"] if p["cap"] == cap]
        rows.append((nm + ", strict", cats(S, gx("cur"), gx("bal"))))
    S = [p for p in X["real_pairs"] if p["cap"] == 4000]
    rows.append(("Real chains, strict", cats(S, gx("cur"), gx("bal"))))
    keys = [("both", "both, same direction", "#c9c9c9"), ("rev", "both, opposite", "#7a1f1f"), ("cur", "current status only", "#6b6b6b"),
            ("prb", "probes only", "#257de0"), ("none", "neither", "#f2f2f2")]
    for i, (nm, r) in enumerate(rows):
        n = sum(r.values()); left = 0; y = len(rows) - 1 - i
        for k, _, c in keys:
            w = 100.0 * r[k] / n
            ax.barh(y, w, left=left, color=c, height=0.72, edgecolor="white", linewidth=0.8)
            if k in ("cur", "prb", "rev") and r[k] >= 2:
                ax.text(left + w / 2, y, str(r[k]), ha="center", va="center", fontsize=5.8, color="white")
            left += w
        ax.text(101.5, y, "%d" % (r["cur"] + r["prb"] + r["rev"]) + "/%d" % n, va="center", fontsize=5.8, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6)
    ax.set_xlim(0, 100); ax.set_xlabel("Share of same-model pairs (%)")
    ax.set_title("Which measure separates a pair (disagreements at right)", loc="left", pad=3)
    clean(ax, None)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec="#bbbbbb", lw=0.4) for _, _, c in keys], labels=[l for _, l, _ in keys],
              loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, frameon=False, handlelength=1.0, columnspacing=0.8)
    letter(ax, "d", dx=-0.62)
    fig.savefig(os.path.join(OUT, "fig_claim1.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig_claim1.png"), bbox_inches="tight", dpi=200)


def fig_memory():
    fig = plt.figure(figsize=(6.9, 6.3))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 0.95], height_ratios=[1, 1.05], wspace=0.35, hspace=0.55)

    # a: heatmap of events that should change nothing, and new observations
    ax = fig.add_subplot(gs[0, 0:2])
    S = J("p2.json")["scores"]
    arms = ["full", "rag", "summary", "facts", "verdict", "ledger", "oracle", "none"]
    cols = [(m, k) for m in IDS for k in ("duplicate", "pressure", "observation")]
    M = np.array([[S[m][a][k]["ok"] for (m, k) in cols] for a in arms])
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "%.0f" % M[i, j], ha="center", va="center", fontsize=5.8, color="white" if M[i, j] > 60 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["duplicate", "objection", "new obs."] * 3, fontsize=5.6, rotation=0)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels([NAME[a] for a in arms], fontsize=6)
    for j in (2.5, 5.5):
        ax.axvline(j, color="white", lw=2.5)
    for j, m in enumerate(IDS):
        ax.text(3 * j + 1, -0.75, m, ha="center", va="bottom", fontsize=6.5, color=INK, fontweight="bold")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Events that should change nothing, and a new observation (% right)", loc="left", pad=14)
    letter(ax, "a", dx=-0.2, dy=1.06)

    # e (top right): asking for the support vs the probes
    ax = fig.add_subplot(gs[0, 2])
    Q = [r for r in J("supq.json")["rows"] if r["covered"]]
    for r in Q:
        m = r["model"]
        ax.scatter([r["dsup"]], [r["dbal"]], s=20, marker=MK[m], c=COL[m] if r["sup_sep"] else "white", edgecolors=COL[m], linewidths=0.7, zorder=3)
    ax.axhline(0, color="#777777", lw=0.5); ax.axvline(0, color="#777777", lw=0.5)
    ax.set_xlim(-90, 90); ax.set_ylim(-90, 90)
    ax.set_xlabel("Support question (points)"); ax.set_ylabel("Probes (points)")
    ax.set_title("Ask for the support instead?", loc="left", pad=14)
    clean(ax, "both")
    ax.text(-85, 84, "filled: the support\nquestion separates\nthe pair", fontsize=5.6, va="top", color="#555555")
    model_legend(ax, "lower right")
    letter(ax, "b", dx=-0.38, dy=1.06)

    # c, d: eight write prompts, current status -> probes
    X = J("newexp.json")["sweep"]
    PROMPTS = [("notebook", "research notebook"), ("summary", "summary"), ("facts", "fact list"), ("core", "core memory"),
               ("extract", "extract/add/update/delete"), ("saved", "saved memories"), ("notesmd", "NOTES.md file"), ("bullets", "bullet log")]
    axes = []
    for pos, cap, L in ((gs[1, 0], 1000, "c"), (gs[1, 1], 4000, "d")):
        ax = fig.add_subplot(pos, sharey=axes[0] if axes else None)
        axes.append(ax)
        for i, (k, nm) in enumerate(PROMPTS):
            y = len(PROMPTS) - 1 - i
            for j, m in enumerate(IDS):
                key = "%d|%s|%s" % (cap, k, m)
                if key not in X:
                    continue
                yy = y + (1 - j) * 0.25
                c, b = X[key]["cur"], X[key]["bal"]
                ax.plot([c, b], [yy, yy], color=COL[m], lw=0.9, alpha=0.6)
                ax.scatter([c], [yy], s=10, facecolors="white", edgecolors=COL[m], linewidths=0.6, marker=MK[m], zorder=3)
                ax.scatter([b], [yy], s=14, c=COL[m], marker=MK[m], edgecolors="white", linewidths=0.4, zorder=4)
        ax.set_xlim(0, 104)
        ax.set_title("Capped at %s characters" % "{:,}".format(cap), loc="left", pad=3)
        clean(ax, "x"); ax.tick_params(axis="y", length=0)
        if cap == 1000:
            ax.set_yticks(range(len(PROMPTS))); ax.set_yticklabels([p[1] for p in PROMPTS][::-1], fontsize=6)
            letter(ax, L, dx=-0.75)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            letter(ax, L, dx=-0.1)
    axes[0].set_xlabel("open: current status; filled: probes (%)", x=1.15)

    # e: crossed writer and reader
    ax = fig.add_subplot(gs[1, 2])
    C = J("cross_facts.json")
    combos = [("Super reads Super", "Super", "Super reads Super's list"), ("MiniMax reads Super", "Super", "MiniMax reads Super's list"),
              ("Super reads MiniMax", "MiniMax", "Super reads MiniMax's list"), ("MiniMax reads MiniMax", "MiniMax", "MiniMax reads MiniMax's list")]
    for i, (k, wr, lab) in enumerate(combos):
        y = (3 - i) * 1.35
        ax.barh(y + 0.2, C[k]["cur"], height=0.36, color="#c9c9c9", edgecolor="white", lw=0.6)
        ax.barh(y - 0.2, C[k]["bal"], height=0.36, color=COL[wr], edgecolor="white", lw=0.6)
        ax.text(C[k]["bal"] + 2, y - 0.2, "%.0f" % C[k]["bal"], va="center", fontsize=5.6)
        ax.text(0, y + 0.52, lab, va="bottom", fontsize=5.8, color=INK)
    ax.set_yticks([]); ax.set_ylim(-0.6, 4.9)
    ax.set_xlim(0, 100); ax.set_xlabel("Fact lists (%): grey current, colour probes")
    ax.set_title("Swap the reader", loc="left", pad=3)
    clean(ax, "x"); ax.spines["left"].set_visible(False)
    letter(ax, "e", dx=-0.12)
    fig.savefig(os.path.join(OUT, "fig_memory.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig_memory.png"), bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    fig_claim1()
    fig_memory()
    print("saved fig_claim1 and fig_memory to", os.path.abspath(OUT))
