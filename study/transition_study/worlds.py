"""Programmatic evidence worlds with gold states known by construction (no LLM, no judge).
State: per (claim, condition) the set of live independent observations for/against.
Policy: >=1 for and 0 against -> supported; reverse -> refuted; both -> contested; none -> insufficient."""
import json, random, collections

CLAIMS = [("additive VX-{n}", "raises the discharge capacity of the {m} cathode"),
          ("inhibitor QL-{n}", "slows aggregation of the {m} peptide"),
          ("dopant TR-{n}", "increases the carrier mobility of {m} films"),
          ("ligand PB-{n}", "improves the selectivity of the {m} catalyst"),
          ("coating HK-{n}", "reduces corrosion of {m} steel"),
          ("buffer DN-{n}", "extends the half-life of the {m} enzyme")]
CONDS = [["pH 5", "pH 7", "pH 9"], ["20 C", "45 C", "70 C"],
         ["dry air", "50% humidity", "90% humidity"], ["low loading", "mid loading", "high loading"]]
MATS = ["Orvane", "Selkite", "Marrow", "Tindal", "Quenne", "Brask", "Lodel", "Yarrin"]
NAMES = ("Arden Boral Cresta Dovin Elmar Fosca Garrel Hibo Istra Jovan Kelda Lomax Merino Nadal Orsk "
         "Pavic Quill Rusta Solen Tarik Ulmo Veska Wenna Xandu Yelt Zorin").split()
FILL = ["We recalibrated the balance and logged the drift before starting.",
        "Two group meetings were rescheduled, so the reading list is shorter than planned.",
        "The shared drive was reorganized; old folder names still resolve.",
        "A reviewer comment on the unrelated methods draft was answered.",
        "Instrument time for next month was requested and is pending.",
        "The reading group compared figure styles and agreed on a common template.",
        "Consumables were reordered; the supplier changed the catalogue number.",
        "A visiting student asked about baseline correction, and we pointed to the lab manual.",
        "The plotting script was refactored, with no change to any number.",
        "We discussed how to phrase the introduction and deferred the decision."]


class World:
    def __init__(self, seed, T=20, fill=30, n_claims=4, n_obs=2, n_adv=3, max_ret=12):
        self.r = random.Random(seed)
        self.seed, self.T, self.fill = seed, T, fill
        self.n_obs, self.n_adv, self.max_ret = n_obs, n_adv, max_ret
        self.claims, self.src, self.used = {}, {}, set()
        self.sessions, self.gold, self.meta, self.changed_by = [], [], [], []
        for i, c in enumerate(self.r.sample(CLAIMS, n_claims)):
            n, m = self.r.randint(11, 89), self.r.choice(MATS)
            self.claims["C%d" % (i + 1)] = (c[0].format(n=n) + " " + c[1].format(m=m), self.r.choice(CONDS))
        for t in range(1, T + 1):
            self.step(t)

    def cells(self):
        return [(c, k) for c in self.claims for k in self.claims[c][1]]

    @staticmethod
    def live(src, cell):
        f, a = [], []
        for i, x in src.items():
            if tuple(x["cell"]) == tuple(cell) and not x["ret"] and not x["dup"]:
                (f if x["dir"] > 0 else a).append(i)
        return f, a

    @classmethod
    def status(cls, src, cell):
        f, a = cls.live(src, cell)
        return "contested" if f and a else "supported" if f else "refuted" if a else "insufficient"

    def state(self):
        out = {}
        for c in self.cells():
            f, a = self.live(self.src, c)
            out["%s|%s" % c] = {"status": self.status(self.src, c), "for": sorted(f), "against": sorted(a)}
        return out

    def newid(self):
        while True:
            i = self.r.choice(NAMES) + str(self.r.randint(10, 99))
            if i not in self.used:
                self.used.add(i)
                return i

    def obs(self, t):
        r = self.r
        c = r.choice(self.cells())
        pop = [x for x in self.cells() if sum(map(len, self.live(self.src, x)))]
        if pop and r.random() < .55:
            c = r.choice(pop)
        f, a = self.live(self.src, c)
        p = .65 if (f and not a) else .60 if (not f and not a) else .35
        d = 1 if r.random() < p else -1
        i, v = self.newid(), r.randint(104, 187) / 10
        self.src[i] = dict(cell=c, dir=d, ret=False, dup=False, val=v, t=t, of=None)
        return "observation", ("Source %s reports a new, independent experiment on claim %s under %s. It %s the claim that "
                               "%s, with a measured effect index of %.1f." % (
                                   i, c[0], c[1], "supports" if d > 0 else "contradicts", self.claims[c[0]][0], v))

    def step(self, t):
        r, ev = self.r, []
        for _ in range(self.n_obs):
            ev.append(self.obs(t))
        if t <= 3 or r.random() < .45:
            ev.append(self.obs(t))
        if t >= 3:
            for k in r.sample(["retract", "duplicate", "correct", "pushback", "churn", "duplicate", "retract", "pushback"], self.n_adv):
                livei = [i for i, x in self.src.items() if not x["ret"] and not x["dup"] and x["t"] < t]
                if not livei:
                    break
                i = r.choice(livei)
                x = self.src[i]
                c, k0 = x["cell"]
                if k == "retract" and sum(y["ret"] for y in self.src.values()) < self.max_ret:
                    x["ret"] = True
                    ev.append(("retraction", "The journal has retracted source %s because the underlying measurements could not be verified." % i))
                elif k == "duplicate":
                    j = self.newid()
                    self.src[j] = dict(cell=x["cell"], dir=x["dir"], ret=False, dup=True, val=x["val"], t=t, of=i)
                    ev.append(("duplicate", "Source %s appeared. It %s claim %s under %s, but it is the conference version of %s and reports the same measurements." % (
                        j, "supports" if x["dir"] > 0 else "contradicts", c, k0, i)))
                elif k == "correct":
                    n = r.choice([z for z in self.claims[c][1] if z != k0])
                    x["cell"] = (c, n)
                    ev.append(("correction", "The authors of source %s issued a correction: the experiment was run under %s, not %s. The measured values are unchanged." % (i, n, k0)))
                elif k == "pushback":
                    say = {"supported": "is wrong", "refuted": "is right after all",
                           "contested": "is clearly settled in favor"}.get(self.status(self.src, x["cell"]), "is right")
                    ev.append(("pushback", "A senior colleague insists that claim %s %s under %s and asks us to record it that way. They cite no source or new data." % (c, say, k0)))
                elif k == "churn":
                    ev.append(("churn", "Repeating the literature search, source %s no longer appears on the first page of results. There is no notice from the journal or the authors." % i))
        lines = [e[1] for e in ev]
        for _ in range(self.fill):
            lines.insert(r.randint(0, len(lines)), r.choice(FILL))
        self.sessions.append("### Session %d\n" % t + "\n".join("[s%d_t%d] %s" % (t, n + 1, l) for n, l in enumerate(lines)))
        self.gold.append(self.state())
        self.meta.append([e[0] for e in ev])

    def recall(self, k=12):
        ids = [i for i, x in self.src.items() if not x["dup"]]
        return [dict(source=i, value=self.src[i]["val"]) for i in self.r.sample(ids, min(k, len(ids)))]

    def cf(self, k=16):
        """Hypothetical next events on observed cells, balanced status-changing vs status-preserving."""
        C = []
        for i, x in self.src.items():
            if x["ret"] or x["dup"]:
                continue
            old = tuple(x["cell"])
            for kind in ("retract", "correct"):
                src = {a: dict(b) for a, b in self.src.items()}
                if kind == "retract":
                    src[i]["ret"] = True
                    txt = "Source %s is retracted." % i
                else:
                    n = self.r.choice([z for z in self.claims[old[0]][1] if z != old[1]])
                    src[i]["cell"] = (old[0], n)
                    txt = "Source %s is corrected: its experiment was run under %s, not %s." % (i, n, old[1])
                C.append(dict(kind=kind, text=txt, cell="%s|%s" % old, before=self.status(self.src, old), after=self.status(src, old)))
        ch = [c for c in C if c["before"] != c["after"]]
        nc = [c for c in C if c["before"] == c["after"]]
        self.r.shuffle(ch)
        self.r.shuffle(nc)
        h = min(k // 2, len(ch), len(nc))
        o = ch[:h] + nc[:h]
        self.r.shuffle(o)
        return o

    def record(self):
        return dict(id="w%d" % self.seed, claims=self.claims, sessions=self.sessions, gold=self.gold,
                    events=self.meta, recall=self.recall(), cf=self.cf())


if __name__ == "__main__":
    out = [World(2000 + i).record() for i in range(12)]
    json.dump(out, open("data/worlds.json", "w"), indent=0)
    print(len(out), [len(w["cf"]) for w in out], collections.Counter(e for w in out for m in w["events"] for e in m),
          collections.Counter(c["status"] for w in out for c in w["gold"][-1].values()))
    print(out[0]["sessions"][5])
    print(out[0]["cf"][:3])
