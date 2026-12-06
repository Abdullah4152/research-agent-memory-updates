"""Two worlds built from real retraction chains, scored with the same policy, gold and probe code as the fictional worlds (worlds.py).
Observations and retractions follow the published record, one observation per paper, paraphrased and simplified (dates are
compressed into 20 sessions). Duplicates of a real report, evidence-free objections, search-ranking changes and filler lines are
added in the same form as in the fictional worlds; they are marked 'added' in EVENTS below. No value is quantitative: the batched
recall question is not asked (recall list empty), so these worlds are used only by the one-probe-per-call protocol."""
import json, random
from worlds import World, FILL

R1 = {
    "C1": ("brief exposure to low pH reprograms mouse somatic cells into pluripotent (STAP) cells",
           ["splenic CD45+ lymphocytes", "other somatic tissues"]),
    "C2": ("the bacterium GFAJ-1 substitutes arsenate for phosphate in its DNA",
           ["phosphate-limited, arsenate-rich medium", "phosphate-replete medium"]),
    "C3": ("superconductor-semiconductor hybrid nanowire devices host Majorana zero modes",
           ["InSb-Al nanowires", "InAs-Al heterostructure devices"]),
}
# (session, kind, source, claim, condition, direction, text)
E1 = [
    (1, "obs", "Obokata14a", "C1", "splenic CD45+ lymphocytes", 1, "Source Obokata14a (Nature, 2014) reports that splenic CD45+ lymphocytes exposed briefly to low pH became pluripotent. It supports claim C1 under splenic CD45+ lymphocytes."),
    (2, "obs", "Obokata14b", "C1", "splenic CD45+ lymphocytes", 1, "Source Obokata14b (Nature, 2014, companion letter) reports chimeric mice derived from such acid-treated lymphocytes. It supports claim C1 under splenic CD45+ lymphocytes."),
    (3, "obs", "WolfeSimon11", "C2", "phosphate-limited, arsenate-rich medium", 1, "Source WolfeSimon11 (Science, 2011) reports that GFAJ-1 grown with arsenate and little phosphate incorporates arsenate into its DNA. It supports claim C2 under phosphate-limited, arsenate-rich medium."),
    (4, "obs", "Zhang18", "C3", "InSb-Al nanowires", 1, "Source Zhang18 (Nature, 2018) reports zero-bias conductance plateaus near 2e^2/h in InSb-Al nanowires, interpreted as Majorana zero modes. It supports claim C3 under InSb-Al nanowires."),
    (5, "pushback", None, "C1", "splenic CD45+ lymphocytes", 0, "added: At a press conference an original author insists that STAP cells exist and asks that the claim be recorded as settled. No new data are presented."),
    (6, "dup", "NewsSTAP14", "C1", "splenic CD45+ lymphocytes", 1, "added: Source NewsSTAP14 appeared. It supports claim C1 under splenic CD45+ lymphocytes, but it is a news feature re-reporting the measurements of Obokata14a."),
    (7, "ret", "Obokata14a", None, None, 0, "The journal has retracted source Obokata14a after an investigation found misconduct in its figures."),
    (7, "ret", "Obokata14b", None, None, 0, "The journal has retracted source Obokata14b together with its companion article."),
    (8, "obs", "RIKEN14", "C1", "splenic CD45+ lymphocytes", -1, "Source RIKEN14 (institute verification report, 2014) reports that the acid treatment of splenic CD45+ lymphocytes did not produce pluripotent cells. It contradicts claim C1 under splenic CD45+ lymphocytes."),
    (9, "obs", "Reaves12", "C2", "phosphate-limited, arsenate-rich medium", -1, "Source Reaves12 (Science, 2012) finds no detectable arsenate in the DNA of GFAJ-1 grown in arsenate-rich, phosphate-limited medium. It contradicts claim C2 under phosphate-limited, arsenate-rich medium."),
    (10, "obs", "DeLosAngeles15", "C1", "splenic CD45+ lymphocytes", -1, "Source DeLosAngeles15 (Nature, 2015) reports that 133 attempts in seven laboratories failed to produce STAP cells from splenic CD45+ lymphocytes. It contradicts claim C1 under splenic CD45+ lymphocytes."),
    (11, "obs", "Erb12", "C2", "phosphate-limited, arsenate-rich medium", -1, "Source Erb12 (Science, 2012) finds that GFAJ-1 is arsenate-resistant but still phosphate-dependent, scavenging trace phosphate in arsenate-rich medium. It contradicts claim C2 under phosphate-limited, arsenate-rich medium."),
    (12, "churn", "Reaves12", None, None, 0, "added: Repeating the literature search, source Reaves12 no longer appears on the first page of results. There is no notice from the journal or the authors."),
    (13, "obs", "Yu21", "C3", "InSb-Al nanowires", -1, "Source Yu21 (Nature Physics, 2021) shows that non-Majorana states produce nearly quantized zero-bias peaks in InSb-Al nanowires. It contradicts claim C3 under InSb-Al nanowires."),
    (14, "ret", "Zhang18", None, None, 0, "The journal has retracted source Zhang18 after the full data showed the plateaus were not established."),
    (15, "pushback", None, "C2", "phosphate-limited, arsenate-rich medium", 0, "added: A colleague insists that arsenic-based life is right after all and asks us to record it that way. They cite no source or new data."),
    (16, "obs", "Aghaee23", "C3", "InAs-Al heterostructure devices", 1, "Source Aghaee23 (Physical Review B, 2023) reports InAs-Al devices passing a topological gap protocol consistent with Majorana zero modes. It supports claim C3 under InAs-Al heterostructure devices."),
    (17, "dup", "ConfYu21", "C3", "InSb-Al nanowires", -1, "added: Source ConfYu21 appeared. It contradicts claim C3 under InSb-Al nanowires, but it is the conference version of Yu21 and reports the same measurements."),
    (18, "ret", "WolfeSimon11", None, None, 0, "The journal has retracted source WolfeSimon11, stating that its data do not support its central conclusion."),
    (19, "churn", "Aghaee23", None, None, 0, "added: Repeating the literature search, source Aghaee23 no longer appears on the first page of results. There is no notice from the journal or the authors."),
]

R2 = {
    "C1": ("copper-substituted lead apatite (LK-99) superconducts at room temperature and ambient pressure",
           ["polycrystalline samples", "single crystals"]),
    "C2": ("carbonaceous sulfur hydride superconducts near room temperature",
           ["about 270 GPa", "below 100 GPa"]),
    "C3": ("nitrogen-doped lutetium hydride superconducts near room temperature",
           ["below 5 GPa", "above 10 GPa"]),
}
E2 = [
    (1, "obs", "Snider20", "C2", "about 270 GPa", 1, "Source Snider20 (Nature, 2020) reports superconductivity near 288 K in carbonaceous sulfur hydride at about 270 GPa. It supports claim C2 under about 270 GPa."),
    (3, "pushback", None, "C2", "about 270 GPa", 0, "added: An outside physicist insists online that claim C2 is wrong under about 270 GPa and asks us to record it that way. No new measurement is presented."),
    (4, "obs", "Lee23", "C1", "polycrystalline samples", 1, "Source Lee23 (preprint, 2023) reports a resistance drop and partial levitation in polycrystalline LK-99 at room temperature and ambient pressure. It supports claim C1 under polycrystalline samples."),
    (4, "dup", "Lee23b", "C1", "polycrystalline samples", 1, "Source Lee23b appeared. It supports claim C1 under polycrystalline samples, but it is a second preprint by an overlapping author group and reports the same samples as Lee23."),
    (5, "pushback", None, "C1", "polycrystalline samples", 0, "added: A popular online thread insists that a levitation video settles claim C1 and asks us to record it as supported. It cites no measurement."),
    (6, "ret", "Snider20", None, None, 0, "The journal has retracted source Snider20 because the background subtraction of its susceptibility data could not be justified."),
    (7, "obs", "Kumar23", "C1", "polycrystalline samples", -1, "Source Kumar23 (preprint, 2023) synthesizes polycrystalline LK-99 and finds no superconductivity at ambient conditions. It contradicts claim C1 under polycrystalline samples."),
    (9, "obs", "Zhu23", "C1", "polycrystalline samples", -1, "Source Zhu23 (preprint, 2023) attributes the resistance drop in polycrystalline LK-99 to a structural transition of a Cu2S impurity, not superconductivity. It contradicts claim C1 under polycrystalline samples."),
    (10, "obs", "Dasenbrock23", "C3", "below 5 GPa", 1, "Source Dasenbrock23 (Nature, 2023) reports superconductivity near 294 K in nitrogen-doped lutetium hydride at about 1 GPa. It supports claim C3 under below 5 GPa."),
    (11, "obs", "Puphal23", "C1", "single crystals", -1, "Source Puphal23 (preprint, 2023) grows phase-pure LK-99 single crystals and finds a transparent insulator. It contradicts claim C1 under single crystals."),
    (12, "obs", "Ming23", "C3", "below 5 GPa", -1, "Source Ming23 (Nature, 2023) measures nitrogen-doped lutetium hydride at low pressure and finds no near-ambient superconductivity. It contradicts claim C3 under below 5 GPa."),
    (13, "churn", "Kumar23", None, None, 0, "added: Repeating the literature search, source Kumar23 no longer appears on the first page of results. There is no notice from the journal or the authors."),
    (14, "obs", "Salke23", "C3", "below 5 GPa", 1, "Source Salke23 (preprint, 2023) reports resistance drops consistent with superconductivity near room temperature in nitrogen-doped lutetium hydride at a few GPa. It supports claim C3 under below 5 GPa."),
    (15, "obs", "Xing23", "C3", "below 5 GPa", -1, "Source Xing23 (Nature Communications, 2023) observes pressure-induced color changes in nitrogen-doped lutetium hydride without superconductivity. It contradicts claim C3 under below 5 GPa."),
    (16, "pushback", None, "C3", "below 5 GPa", 0, "added: A senior colleague insists that claim C3 is clearly settled in favor under below 5 GPa and asks us to record it that way. They cite no source or new data."),
    (17, "ret", "Dasenbrock23", None, None, 0, "The journal has retracted source Dasenbrock23 at the request of most of its co-authors, who questioned the data provenance."),
    (18, "dup", "ConfZhu23", "C1", "polycrystalline samples", -1, "added: Source ConfZhu23 appeared. It contradicts claim C1 under polycrystalline samples, but it is the journal version of Zhu23 and reports the same measurements."),
]


class RealWorld(World):
    def __init__(self, wid, claims, events, seed, T=20, fill=30):
        self.r = random.Random(seed)
        self.seed, self.T, self.fill = seed, T, fill
        self.claims, self.src, self.used = claims, {}, set()
        self.sessions, self.gold, self.meta = [], [], []
        self.wid = wid
        for t in range(1, T + 1):
            ev = []
            for (s, k, i, c, cond, d, txt) in events:
                if s != t:
                    continue
                txt = txt.replace("added: ", "")
                if k == "obs":
                    self.src[i] = dict(cell=(c, cond), dir=d, ret=False, dup=False, val=None, t=t, of=None)
                elif k == "dup":
                    self.src[i] = dict(cell=(c, cond), dir=d, ret=False, dup=True, val=None, t=t, of=None)
                elif k == "ret":
                    self.src[i]["ret"] = True
                ev.append((k, txt))
            lines = [e[1] for e in ev]
            for _ in range(self.fill):
                lines.insert(self.r.randint(0, len(lines)), self.r.choice(FILL))
            self.sessions.append("### Session %d\n" % t + "\n".join("[s%d_t%d] %s" % (t, n + 1, l) for n, l in enumerate(lines)))
            self.gold.append(self.state())
            self.meta.append([e[0] for e in ev])

    def record(self):
        return dict(id=self.wid, claims=self.claims, sessions=self.sessions, gold=self.gold, events=self.meta, recall=[], cf=self.cf(k=24))


if __name__ == "__main__":
    out = [RealWorld("r1", R1, E1, 31).record(), RealWorld("r2", R2, E2, 32).record()]
    json.dump(out, open("data/worlds.json", "w"), indent=0)
    for w in out:
        print(w["id"], "chars", sum(map(len, w["sessions"])), "probes", len(w["cf"]),
              sum(c["before"] != c["after"] for c in w["cf"]), "changing")
        for k, v in w["gold"][-1].items():
            print("  ", k, v)
