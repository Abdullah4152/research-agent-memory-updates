"""Section 5.3 paragraphs and headline numbers from results/panel.json and results/final_panel.json.
Writes results/sec53.json (paragraph texts keyed by their bold lead) and results/paper_nums.json (tokens for merge.py)."""
import json, os, re
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, "results", "panel.json")))
F = json.load(open(os.path.join(HERE, "results", "final_panel.json")))
M = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
NAME = {M[0]: "Super", M[1]: "Ultra", M[2]: "MiniMax"}
D = ["full", "rag", "summary", "facts", "verdict", "ledger"]


def g(arm, m, k):
    return P[arm][m][k]


def rng(arm, k, f="%.0f"):
    v = [g(arm, m, k) for m in M]
    lo, hi = min(v), max(v)
    return (f % lo) if round(lo) == round(hi) else (f % lo) + "--" + (f % hi)


def ratio():
    v = [(g("full", m, "bal") - g("verdict", m, "bal")) / (g("full", m, "cur") - g("verdict", m, "cur")) for m in M]
    return "%.1f to %.1f" % (min(v), max(v))


def rng3(a, k):
    v = [T3[a][m]["all"][k] for m in M]
    return "%.0f" % min(v) if round(min(v)) == round(max(v)) else "%.0f--%.0f" % (min(v), max(v))


def gap(k):
    v = [g("full", m, k) - g("verdict", m, k) for m in M]
    return "%.0f--%.0f" % (min(v), max(v))


# sources kept by the neutral fact-list prompt (final memory names >= 5 source ids)
kept = {}
for m in M:
    n = 0
    for l in open(os.path.join(HERE, "raw", m.replace("/", "_") + ".jsonl"), encoding="utf8"):
        r = json.loads(l)
        if r["design"] == "facts":
            n += len(set(re.findall(r"\b[A-Z][a-z]+\d{2}\b", r["mems"][-1]))) >= 5
    kept[m] = n

tau = {m: kendalltau([g(d, m, "cur") for d in D], [g(d, m, "bal") for d in D])[0] for m in M}
by_cur = sorted(M, key=lambda m: -g("facts", m, "cur"))
by_bal = sorted(M, key=lambda m: -g("facts", m, "bal"))
f3 = F["F3"]
f3r = F["F3_resolved"]
T3 = json.load(open(os.path.join(HERE, "results", "threeway.json")))
def t3(a, m, k):
    return T3[a][m]["all"][k]

S = {}
S["Study."] = (r"""We generated 12 fictional worlds. Each follows four claims under three conditions for 20 sessions (about 66,000 characters) of observations, retractions, condition corrections, duplicate reports, evidence-free objections and search-ranking changes. The gold state is computed: a claim under a condition is supported, refuted, contested or insufficient according to its live independent observations. Each model maintains six memories: the full transcript (\textsc{Full}), BM25 over sessions (\textsc{Rag}, top three), a rewritten prose summary, a fact list written under a neutral prompt (add, update or delete facts; nothing about sources), conclusions only (\textsc{Verdict}) and a typed ledger of live supporting and contradicting sources (\textsc{Ledger}). Written memories are rewritten after every session and capped at 4,000 characters.@DEPSENT@ Each world has 12 or 16 hypothetical retractions or corrections of a live source, half of which change the probed status, asked one per call with ``undetermined'' allowed. An \emph{oracle} arm receives the gold state and a \emph{none} arm no memory. Every arm runs on the same three models, Nemotron-3.5-Super-120B, Nemotron-3-Ultra-550B and MiniMax-M3.1, and a world enters a comparison only if all three completed it. Predictions and three falsifiers were fixed before the first model call of the study and are reused unchanged (Appendix~\ref{app:pre}); intervals are 95\% world-clustered bootstrap intervals. Gold is computed rather than judged because a model judge we validated on expert gold answers accepted only 51.3\% of them on all gates (Appendix~\ref{app:judge2}).""")

# every memory on the panel: six designs, plus the deployed designs once they are complete on all three models
SYSD = [a for a in ("mem0", "letta", "notes") if P.get(a, {}).get("worlds")]
S["Study."] = S["Study."].replace("@DEPSENT@", (r""" We also re-implement three deployed memory designs from their published prompts: Mem0 (fact extraction, then ADD/UPDATE/DELETE against stored facts, top-10 retrieval; \citealp{chhikara2025mem0}), Letta (a 2,000-character core block plus recall over past sessions; \citealp{packer2023memgpt}) and a notes file. Letta writes with the update policy in its prompt, Mem0 with its published prompts only and the notes file without the policy; all three are read with it.""") if len(SYSD) == 3 else "")
LAB = {"full": r"\textsc{Full}", "rag": r"\textsc{Rag}", "summary": r"\textsc{Summary}", "facts": r"\textsc{Facts}",
       "ledger": r"\textsc{Ledger}", "mem0": "Mem0", "zep": "Zep", "letta": "Letta", "notes": "notes"}
# Mem0 excluded from all comparisons: its re-implementation fails the sanity check (current status within 20 points of no memory on Super and Ultra)
pts = [(a, m, g(a, m, "cur"), g(a, m, "bal")) for a in D + SYSD if a not in ("verdict", "mem0") for m in M]
band = [p for p in pts if 70 <= round(p[2]) <= 90]
import numpy as _np
_c, _b = _np.array([p[2] for p in pts]), _np.array([p[3] for p in pts])
r2 = _np.corrcoef(_c, _b)[0, 1] ** 2
lo, hi = min(band, key=lambda p: p[3]), max(band, key=lambda p: p[3])
def _rev(key, gap=0):
    tot = rev = 0
    for _m in M:
        _b = [q for q in band if q[1] == _m]
        for x in _b:
            for y in _b:
                if x[2] > y[2]:
                    tot += 1
                    rev += P[x[0]][_m][key] + gap < P[y[0]][_m][key]
    return tot, rev
REV = dict(pairs=_rev("bal")[0], rev=_rev("bal")[1], rev10=_rev("bal", 10)[1], revnc=_rev("bal_nc")[1])
_PR = json.load(open(os.path.join(HERE, "results", "pairs.json")))
_sg = lambda q, k: q["ci"][k][0] > 0 or q["ci"][k][1] < 0
_ns = [q for q in _PR["pairs"] if not _sg(q, "cur")]
PR = dict(n=len(_PR["pairs"]), ns=len(_ns), sep=sum(_sg(q, "bal") for q in _ns), sepnc=sum(_sg(q, "bal_nc") for q in _ns),
          both=sum(_sg(q, "bal") and _sg(q, "bal_nc") for q in _ns),
          lo=min(abs(q["dbal"]) for q in _ns if _sg(q, "bal")), hi=max(abs(q["dbal"]) for q in _ns if _sg(q, "bal")),
          rev=sum(1 for q in _PR["pairs"] if q["dcur"] and _sg(q, "bal") and (q["dbal"] > 0) != (q["dcur"] > 0)),
          revnc=sum(1 for q in _PR["pairs"] if q["dcur"] and _sg(q, "bal_nc") and (q["dnc"] > 0) != (q["dcur"] > 0)),
          r2lo=100 * _PR["r2_ci"][0], r2hi=100 * _PR["r2_ci"][1], bh=_PR["bh_ns"]["bal"], bhnc=_PR["bh_ns"]["bal_nc"])
nums_band = dict(n=len(pts), nb=len(band), lo=lo[3], hi=hi[3], r2=r2,
                 nclo=min(P[a][m]["bal_nc"] for a, m, _, _ in band), nchi=max(P[a][m]["bal_nc"] for a, m, _, _ in band))
S["Same current status, different futures."] = (
    r"""That a memory without sources cannot answer probes about them is Proposition~\ref{prop:insuff}, not a finding; the study measures how often realistic designs and prompts drop what the policy needs, and whether current status shows it. Leave aside the conclusion-only memory, which is built to fail. Of the other %d memories (%s memory designs, counting the deployed systems, on three models), %d answer 70--90\%% of current statuses correctly, a band in which a current-status benchmark would call them comparable (shaded in Table~\ref{tab:compact}); after one hypothetical event their balanced accuracy ranges from %.0f\%% (%s on %s) to %.0f\%% (%s on %s). The band is descriptive; the test does not depend on it. Of all %d same-model pairs of these memories, current status cannot separate %d (the 95\%% paired, world-clustered interval of the difference includes zero); the probes separate %d of them, by %.0f to %.0f points (%d with ``undetermined'' as no change, %d under both conventions; %d and %d after Benjamini--Hochberg correction across the %d). Significant reversals are rarer: %d pairs (%d with no-change scoring) are ordered oppositely with the counterfactual interval excluding zero. Scoring ``undetermined'' as no change rather than as wrong still leaves a %.0f--%.0f\%% range, and the share answered confidently wrong ranges from %.0f to %.0f\%%. Across all %d memories, current-status accuracy explains %.0f\%% of the variance in counterfactual accuracy (%.0f--%.0f\%% resampling memories), so it is a fair proxy on average and fails where memories are close on it, which is where a benchmark has to decide. The sharpest pair shares one neutral prompt: the fact lists written by Super and MiniMax answer %.0f and %.0f\%% of current statuses, and %.0f and %.0f\%% after the event (%.0f and %.0f\%% with ``undetermined'' as no change). The prompt says nothing about sources; the final Super list names its sources in %d of 12 worlds against %d for MiniMax (%d for Ultra, which scores %.0f\%%), and Super's list answers ``undetermined'' to %.0f\%% of probes: honest given what it holds, wrong against the true state, which is what a user of the memory needs. The ledger is not right by construction either: it scores %s on the three models, so keeping a ledger current is itself a skill the probes measure."""
    % (len(pts), "%d" % (len(D) - 1 + len([a for a in SYSD if a != "mem0"])), len(band), lo[3], LAB[lo[0]], NAME[lo[1]], hi[3], LAB[hi[0]], NAME[hi[1]],
       PR["n"], PR["ns"], PR["sep"], PR["lo"], PR["hi"], PR["sepnc"], PR["both"], PR["bh"], PR["bhnc"], PR["ns"], PR["rev"], PR["revnc"],
       min(P[a][m]["bal_nc"] for a, m, _, _ in band), max(P[a][m]["bal_nc"] for a, m, _, _ in band),
       min(t3(a, m, "wrong") for a, m, _, _ in band), max(t3(a, m, "wrong") for a, m, _, _ in band),
       len(pts), 100 * r2, PR["r2lo"], PR["r2hi"],
       g("facts", M[0], "cur"), g("facts", M[2], "cur"), g("facts", M[0], "bal"), g("facts", M[2], "bal"), g("facts", M[0], "bal_nc"), g("facts", M[2], "bal_nc"),
       kept[M[0]], kept[M[2]], kept[M[1]], g("facts", M[1], "bal"), t3("facts", M[0], "abst"),
       ", ".join("%.0f" % g("ledger", m, "bal") for m in M[:-1]) + " and %.0f\\%%" % g("ledger", M[-1], "bal")))

S["Current statuses hide what updating needs."] = (
    r"""Balanced accuracy is the mean accuracy over status-changing and status-preserving probes, against the true state; ``undetermined'' counts as wrong unless stated, and answers are also split into right, undetermined and wrong. We score against the true state, not against what a memory's record supports, because for free text the latter would need a judge; the oracle arm and the calibration below locate the reader's share instead. On every model the oracle scores 100\%% (Table~\ref{tab:compact}), so a shortfall lies in what the memory keeps or returns, not in applying the policy. Two arms anchor the scale. The transcript reaches %s\%%. The conclusion-only memory enacts Proposition~\ref{prop:insuff} on purpose: it answers %s\%% of current statuses correctly but is at chance after one event (%s\%% with abstention as no change, %s\%% as wrong), a deficit to the transcript of %s points after the event against %s on current status. The memories above lose support without being told to."""
    % (rng("full", "bal", "%.1f"), rng("verdict", "cur"), rng("verdict", "bal_nc"), rng("verdict", "bal", "%.1f"), gap("bal"), gap("cur")))

S["One neutral prompt, different rankings."] = (
    r"""The fact-list prompt says nothing about sources, and models differ in what they keep: the final fact list names its sources in %d of 12 worlds for Super, %d for Ultra and %d for MiniMax. Current status ranks the three fact lists %s; after one hypothetical event, balanced accuracy ranks them %s, moving MiniMax from last to first. The ranking follows whether the model kept what each conclusion rests on, which no current-status score can see (Proposition~\ref{prop:insuff}). The ledger is not right by construction either: it scores %s on the three models, so keeping a ledger current is itself a skill the probes measure, and the summary ranges from %s."""
    % (kept[M[0]], kept[M[1]], kept[M[2]],
       ", ".join("%s (%.0f\\%%)" % (NAME[m], g("facts", m, "cur")) for m in by_cur),
       ", ".join("%s (%.0f\\%%)" % (NAME[m], g("facts", m, "bal")) for m in by_bal),
       ", ".join("%.0f" % g("ledger", m, "bal") for m in M[:-1]) + " and %.0f\\%%" % g("ledger", M[-1], "bal"),
       "%.0f to %.0f\\%%" % (min(g("summary", m, "bal") for m in M), max(g("summary", m, "bal") for m in M))))

S["Falsifiers."] = (
    r"""Of the three falsifiers, F2 (verdict within noise of the ledger) did not occur on any model, and F3 did not occur: among episodes whose current status is right, counterfactual accuracy is %.1f\%% when the stored support set is right and %.1f\%% when it is not (difference %.1f points [%.1f, %.1f]), counting only the %d of %d episodes whose counterfactual reply parsed; counting cells instead and scoring unparsed replies wrong, as the fixed protocol does, gives %.1f points. F1 occurred for %s: current-status accuracy orders the six designs exactly as counterfactual accuracy does (Kendall $\tau=1.00$; %s). Within one model, current status can therefore rank designs correctly; it fails where memories agree on current status, and across models it ranks the same design's memories in a different order. F3 is computed on the batched protocol, where each state report also lists the supporting and contradicting sources, over cells with a reported status (Appendix~\ref{app:unres}). P1, P2, P4 and P5 can be judged only on the batched protocol, because only it records support sets, recall and transitions; its unresolved replies, scored wrong, make these outcomes weaker evidence than the one-probe-per-call results of Section~\ref{sec:cfstudy}."""
    % (f3r["with_support"], f3r["without"], f3r["diff"], f3r["ci"][0], f3r["ci"][1], f3r["episodes"], f3r["of"], f3["diff"], " and ".join(NAME[m] for m in M if tau[m] > 0.999), ", ".join("%.2f for %s" % (tau[m], NAME[m]) for m in M if tau[m] <= 0.999)))

S["The oracle arm is what makes a score about memory."] = (
    r"""The oracle reads a structured state, so it shows that the models can apply the policy, not that they read every format equally well; the calibration below closes part of that gap for ledgers. A counterfactual score measures memory only next to its oracle; a benchmark that reports a memory score without one cannot say whether a low score belongs to the memory or to the reader.""")

nums = {
    "MODELS": "three models",
    "ABSRES": (r"on three models, memories that answer 70--90\%% of current statuses correctly answer %.0f to %.0f\%% of balanced probes correctly after one hypothetical retraction or correction (%.0f to %.0f\%% if abstaining is counted as not updating, which scores 50). Two fact lists written under the same neutral prompt score %.0f and %.0f\%% on current status but %.0f and %.0f\%% after the event, depending on the model that writes the list. Every model given the true state scores 100\%%, so the models can apply the policy and the shortfall lies in what memory keeps or returns."
               % (nums_band["lo"], nums_band["hi"], nums_band["nclo"], nums_band["nchi"], g("facts", M[0], "cur"), g("facts", M[2], "cur"), g("facts", M[0], "bal"), g("facts", M[2], "bal"))),
    "INTRES": (r"memories within one 20-point band of current-status accuracy answer %.0f to %.0f\%% of probes correctly after one hypothetical event, counting ``undetermined'' as no change (%.0f to %.0f\%% counting it as wrong), and of %d same-model memory pairs that current status cannot separate, the probes separate %d, while an oracle scores 100\%%; in the sharpest case, two fact lists written under the same prompt, the difference depends on the model that writes the list and is invisible to current status"
               % (nums_band["nclo"], nums_band["nchi"], nums_band["lo"], nums_band["hi"], PR["ns"], PR["sep"])),
    "CONCRES": (r"on three models, memories within 20 points of each other on current status answer %.0f to %.0f\%% of probes correctly after one hypothetical event (abstentions counted as wrong), and two fact lists written under the same prompt score %.0f and %.0f\%% on current status but %.0f and %.0f\%% after it (%.0f and %.0f\%% with abstention as no change)."
                % (nums_band["lo"], nums_band["hi"], g("facts", M[0], "cur"), g("facts", M[2], "cur"), g("facts", M[0], "bal"), g("facts", M[2], "bal"), g("facts", M[0], "bal_nc"), g("facts", M[2], "bal_nc"))),
}
_sys = [a for a in ("mem0", "letta", "notes") if P.get(a, {}).get("worlds")]
_syslo = min(P[a][m]["bal"] for a in _sys for m in M) if len(_sys) == 3 else None
_syshi = max(P[a][m]["bal"] for a in _sys for m in M) if len(_sys) == 3 else None
_ltj = json.load(open(os.path.join(HERE, "results", "late_text.json"))) if os.path.exists(os.path.join(HERE, "results", "late_text.json")) else {}
_tau = list(_ltj.get("realized", {}).get("tau", {}).values())
_lme = json.load(open(os.path.join(HERE, "results", "lme.json"))) if os.path.exists(os.path.join(HERE, "results", "lme.json")) else {}
nums["ABSTRACT"] = (
    r"Memory benchmarks for language agents score whether an agent recalls what it was told: the latest value, or an answer consistent with past conversations. "
    r"This position paper argues that such scoring is not enough to judge the memory of research agents. Chat memory overwrites, but scientific evidence aggregates: "
    r"whether a conclusion survives a retraction depends on which independent, in-scope sources support it, so two memories can agree on every current status "
    r"and still disagree after one retraction. Research-agent memory should therefore be evaluated by the updates it supports: its answers after "
    r"retractions and corrections, balanced between events that should and should not change a status, scored against a published update policy and read "
    r"next to an oracle given the true state; posing the events hypothetically to one fixed memory makes this cheap. In a judge-free study on three models, current status is a fair proxy on average, but of %d same-model memory pairs it cannot separate, "
    r"the probes separate %d--%d after correction for multiple comparisons, while every model given the true state scores 100\%%"
    % (PR["ns"], min(PR["bh"], PR["bhnc"]), max(PR["bh"], PR["bhnc"]))
    + r". "
    + ((r"Delivered as real events, balanced probes rank designs the same way (Kendall $\tau$ %.2f--%.2f), and retrieval and conclusion-only memories fail the same way in two worlds built from documented retraction chains. " % (min(_tau), max(_tau))) if _tau else "")
    + (_lme.get("abs", "") + " " if _lme.get("abs") else "")
    + r"We list concrete changes for benchmark builders and memory-system developers.")
nums["LMEREF"] = r" (Section~\ref{sec:cfstudy} does so for LongMemEval)" if _lme.get("para") else ""
_lt = os.path.join(HERE, "results", "late_text.json")
if os.path.exists(_lt) and json.load(open(_lt)).get("flags", {}).get("realized"):
    _tau = json.load(open(_lt))["realized"]["tau"].values()
    nums["ABSRES"] += r" Delivering the event instead of posing it leaves the ranking of six memory designs nearly unchanged (Kendall $\tau$ %.2f--%.2f)." % (min(_tau), max(_tau))
json.dump(S, open(os.path.join(HERE, "results", "sec53.json"), "w"), indent=1)
json.dump(nums, open(os.path.join(HERE, "results", "paper_nums.json"), "w"), indent=1)
for k, v in S.items():
    print("\\textbf{%s} %s\n" % (k, v))
print(json.dumps(nums, indent=1))
