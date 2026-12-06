#!/bin/bash
# Later arms on one model: eight write prompts at two budgets, the oracle written in three formats, the real retraction
# chains at two budgets, the mem0ai library and histories longer than the reading window. Saved outputs of these runs
# are in outputs/; this script re-creates them. Every step resumes from its output files, so it can simply be re-run.
# usage: bash study/transition_study/later_arms.sh MODEL KEYFILE
set -e
cd "$(dirname "$0")"
M="$1"; K="$2"

# 1. write prompts: memories capped at 1,000 and 4,000 characters
for cap in 1000 4000; do
  for v in extract saved notesmd bullets facts core; do
    for i in 1 2; do VARIANT=$v CAP=$cap WORKERS=4 python sweep.py "$M" "$K"; done
  done
done
for v in ledger notebook summary; do
  for i in 1 2; do VARIANT=$v CAP=1000 WORKERS=4 python capped.py "$M" "$K"; done
done

# 2. the true state written as prose, a fact list and a ledger
for f in prose facts ledger; do
  for i in 1 2; do FMT=$f WORKERS=4 python fmtoracle.py "$M" "$K"; done
done

# 3. real retraction chains at both budgets, each in its own copy of study/realcase
for cap in 4000 1000; do
  D=../realcase_$cap
  [ -d "$D" ] || { cp -r ../realcase "$D"; rm -rf "$D/raw" "$D/perprobe"; mkdir -p "$D/raw"; }
  (cd "$D" && for i in 1 2 3; do CAP=$cap python run.py "$M" "$K" 4 4; done
              for i in 1 2 3; do CAP=$cap WORKERS=4 python perprobe.py "$M" "$K"; done)
done

# 4. the open-source mem0ai library, unchanged (pip install mem0ai)
for i in 1 2 3; do WORKERS=4 python mem0run.py "$M" "$K" 12; done

# 5. histories past the reading window: a copy of the study on the padded worlds, no stored memories from earlier runs;
#    the transcript arm reads the most recent 400,000 characters
L=../transition_study_long
if [ ! -d "$L" ]; then
  python gen_long.py
  cp -r . "$L"
  for d in raw patched perprobe probes2 systems oracle; do rm -rf "$L/$d"; done
  mkdir -p "$L/raw"
  cp "$L/data/worlds_long.json" "$L/data/worlds.json"
  python - "$L/run.py" <<'EOF'
import sys
p = sys.argv[1]; s = open(p, encoding="utf8").read()
a = 'return "SESSION HISTORY:\\n" + "\\n\\n".join(w["sessions"][:t])'
assert a in s
s = s.replace(a, 'return "SESSION HISTORY (most recent part that fits the reading window):\\n" + "\\n\\n".join(w["sessions"][:t])[-400000:]')
open(p, "w", encoding="utf8").write(s)
EOF
fi
(cd "$L" && for i in 1 2 3; do python run.py "$M" "$K" 12 12; done
            for i in 1 2 3; do WORKERS=10 python perprobe.py "$M" "$K"; done)
echo "later arms done for $M"
