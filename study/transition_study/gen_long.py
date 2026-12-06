"""Long-history worlds (round 21): every session of the 12 worlds is padded with neutral filler lines (no evidence content,
seeded) to about 32,000 characters, so a world's history (about 640,000 characters) exceeds a 128k-token reading window.
Events, sources, gold and probes are unchanged. Writes data/worlds_long.json."""
import json, random
from worlds import FILL
TARGET = 32000
W = json.load(open("data/worlds.json"))
for w in W:
    r = random.Random("long-" + w["id"])
    S = []
    for s in w["sessions"]:
        head, *lines = s.split("\n")
        n = 0
        while len(head) + sum(len(x) + 1 for x in lines) < TARGET:
            n += 1
            lines.insert(r.randint(0, len(lines)), "[note %d] %s" % (n, r.choice(FILL)))
        S.append("\n".join([head] + lines))
    w["sessions"] = S
json.dump(W, open("data/worlds_long.json", "w"))
print(len(W), "worlds; mean history", sum(sum(len(s) for s in w["sessions"]) for w in W) // len(W), "chars; FILL variants", len(FILL))
