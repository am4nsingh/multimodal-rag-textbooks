#!/usr/bin/env bash
# Candidate changes to the full pipeline, measured on the second development set (Vol. 1,
# eval/dev_up1). Each variant is run REPEAT times and saved as eval/runs/dev2_<variant>_r<i>.json;
# compare each with dev2_full (paired, same questions). Never run on the held-out or test sets.
#
#   bash eval/run_variants.sh              # all variants
#   bash eval/run_variants.sh full quote   # only these
cd "$(dirname "$0")/.."
set -f  # the JSON lists in the settings below are not file patterns
PY=${PY:-rag/Scripts/python.exe}
REPEAT=${REPEAT:-3}
PDF=books/university-physics-volume-1.pdf
QUESTIONS=eval/dev_up1/questions_dev_up1.json
mkdir -p logs

while read -r variant args; do
  [ -z "$variant" ] && continue
  if [ $# -gt 0 ] && [[ " $* " != *" $variant "* ]]; then continue; fi
  echo "== $variant $(date +%H:%M)"
  PYTHONIOENCODING=utf-8 "$PY" -m src.evaluation.quick_eval --pdf "$PDF" --questions "$QUESTIONS" \
    --name "dev2_${variant}" --repeat "$REPEAT" $args \
    > "logs/dev2_${variant}.out" 2>&1 || echo "FAILED $variant"
done <<LIST
full
naive       --baseline naive
printed     --set generation.answer_style=["printed_result"]
quote       --set generation.answer_style=["quote_first"]
answer9b    --set models.answer_llm=qwen3.5:latest
LIST
echo "== done $(date +%H:%M)"
