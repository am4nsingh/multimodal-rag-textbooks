#!/usr/bin/env bash
# Step L7 (calculator with unit names, unit check and stating the result), 3 runs each:
# third development set (both books), second development set, and the held-out set
# (reported as a held-out run). Same settings as L6; the code changed (commit f792fb1).
#
#   bash eval/run_units.sh            # everything, about 4 h
#   bash eval/run_units.sh dev3 dev2  # only these
cd "$(dirname "$0")/.."
set -f
PY=${PY:-rag/Scripts/python.exe}
CALC='--set generation.answer_style=["calculator"]'
mkdir -p logs
run() {  # name pdf questions
  echo "== $1 $(date +%H:%M)"
  PYTHONIOENCODING=utf-8 "$PY" -m src.evaluation.quick_eval --pdf "$2" --questions "$3" \
    --name "$1" --repeat 3 $CALC > "logs/$1.out" 2>&1 || echo "FAILED $1"
}
want() { [ $# -eq 0 ] || [[ " $ARGS " == *" $1 "* ]]; }
ARGS="$*"
if want dev3 || [ -z "$ARGS" ]; then
  run dev3_up2_L7_units books/university-physics-volume-2.pdf eval/dev3/questions_dev3_up2.json
  run dev3_sn_L7_units books/simple-nature.pdf eval/dev3/questions_dev3_sn.json
fi
if want dev2 || [ -z "$ARGS" ]; then
  run dev2_units books/university-physics-volume-1.pdf eval/dev_up1/questions_dev_up1.json
fi
if want heldout || [ -z "$ARGS" ]; then
  run heldout_setup_L7_units books/university-physics-volume-1.pdf eval/heldout/questions_heldout.json
fi
echo "== done $(date +%H:%M)"
