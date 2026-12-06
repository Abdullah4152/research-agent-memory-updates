#!/bin/bash
# Real-retraction worlds on one panel model: write memories (6 designs), then one probe per call (+ oracle and no-memory arms).
cd "$(dirname "$0")"
K="${NVIDIA_KEYS_FILE:?set NVIDIA_KEYS_FILE to a file with one API key per line}"
M=$1
for i in 1 2 3; do python run.py $M "$K" 2 6; done
for i in 1 2 3; do WORKERS=4 python perprobe.py $M "$K"; done
echo "REAL DONE $M"
