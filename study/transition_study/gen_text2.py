"""Section 5.3 paragraph on the re-implemented deployed memory designs (results/panel.json: mem0, letta, notes; Zep dropped: incomplete on MiniMax).
Written only when every deployed design is complete on all three panel models; otherwise exits without writing,
and the paper reports no deployed-system result. Appends to results/sec53.json."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, "results", "panel.json")))
M = os.environ["PANEL"].split(",") if os.environ.get("PANEL") else ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash"]
SYS = [("mem0", "Mem0"), ("notes", "a notes file"), ("letta", "Letta")]
for a, _ in SYS:
    if not P.get(a, {}).get("worlds"):
        sys.exit("deployed design incomplete on the panel: " + a)
T3 = json.load(open(os.path.join(HERE, "results", "threeway.json")))


def span(v):
    lo, hi = min(v), max(v)
    return "%.0f" % lo if round(lo) == round(hi) else "%.0f--%.0f" % (lo, hi)


def r(a, k):
    return span([P[a][m][k] for m in M])


wr = lambda a: span([T3[a][m]["all"]["wrong"] for m in M])
w = min(P[a]["worlds"] for a, _ in SYS)
full = r("full", "bal")
S = json.load(open(os.path.join(HERE, "results", "sec53.json")))
S["Chat-memory designs fail earlier."] = (
    r"""We re-implemented three deployed memory designs from their published prompts (%d worlds): Mem0 extracts facts and overwrites them, Letta keeps a small core block with recall over past sessions, and a notes file is rewritten each session. Each is built for chat, where the newest statement replaces the old, and none keeps the sources a claim rests on. After one hypothetical event they score %s (balanced accuracy, against %s\%% for the transcript). Letta, the strongest, answers %s\%% of current statuses correctly, the band in which a current-status benchmark would rank it with the ledger, yet answers %s\%% of probes confidently wrong. Our Mem0 re-implementation answers only %s\%% of current statuses on Super and Ultra, so it may understate the deployed system; we treat all three as designs in the style of these systems, not as the products. The conversational benchmarks these systems report on \citep{chhikara2025mem0,packer2023memgpt} ask what was said, not what the evidence now supports."""
    % (w, "; ".join("%s %s\\%%" % (n, r(a, "bal")) for a, n in SYS), full, r("letta", "cur"), wr("letta"), " and ".join("%.0f" % P["mem0"][m]["cur"] for m in M[:2])))
json.dump(S, open(os.path.join(HERE, "results", "sec53.json"), "w"), indent=1)
print(S["Chat-memory designs fail earlier."])
