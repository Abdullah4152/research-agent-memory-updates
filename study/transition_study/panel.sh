#!/bin/bash
# Every arm, every panel model. All steps resume from their output files.
# usage: bash panel.sh MODEL KEYFILE LOGFILE
M="$1"; K="$2"; LOG="$3"
cd "$(dirname "$0")"
export RPM=${RPM:-10}
step() { echo "=== $(date +%H:%M) $M $*" >> "$LOG"; python -u "$@" >> "$LOG" 2>&1; }
step pilot_panel.py "$M" "$K"
step run.py "$M" "$K" 12 ${WORKERS:-12}
step perprobe.py "$M" "$K"
step oracle.py "$M" "$K"
step degrade.py "$M" "$K"
step policy2.py "$M" "$K"
step factsrc.py "$M" "$K"
step probes2.py "$M" "$K"
step longctx.py "$M" "$K" 360
step sysmem.py "$M" "$K" mem0,zep,letta,notes 12
echo "=== $(date +%H:%M) $M PANEL DONE" >> "$LOG"
