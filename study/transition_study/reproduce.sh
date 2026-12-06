#!/bin/bash
# Re-score every arm from the saved model outputs and redraw the appendix figures. Makes no API calls.
# usage: bash study/transition_study/reproduce.sh
set -e
cd "$(dirname "$0")"
export PANEL=nvidia/nemotron-3.5-super-vl-120b-a12b,nvidia/nemotron-3-ultra-550b-a55b,minimaxai/minimax-m3.1-flash
python panel_score.py > results/panel.txt          # main study: Table 2 and the per-arm scores
python pairs.py > /dev/null                        # all 63 same-model pairs, world-clustered bootstrap
python aux_score.py > results/aux_panel.txt || true
python late_score.py > /dev/null                   # late arms (Table 5)
python crossscore.py > /dev/null                   # crossed writer and reader
python ragk_score.py > /dev/null                   # retrieval with 10 of 20 sessions
python supq.py > /dev/null                         # fixed-history support question
python lme_score.py > /dev/null || echo "LongMemEval: place longmemeval_oracle.json first (see README)"
python newexp_score.py > /dev/null                 # eight write prompts, real chains, mem0ai library, oracle formats
python lastexp_score.py > /dev/null                # histories longer than the reading window
(cd ../realcase && python panel_score.py > results/panel.txt)
python fig_paper.py                             # appendix Figures 1 and 2 -> paper/figures
echo "done: results/*.json and paper/figures"
