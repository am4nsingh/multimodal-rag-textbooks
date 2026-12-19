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
  # quick_eval adds _r<i> only when repeating; keep the suffix for a single run too, so
  # report.py finds it and a later REPEAT=3 run skips it and adds r2 and r3.
  name="dev2_${variant}"; [ "$REPEAT" -eq 1 ] && name="${name}_r1"
  PYTHONIOENCODING=utf-8 "$PY" -m src.evaluation.quick_eval --pdf "$PDF" --questions "$QUESTIONS" \
    --name "$name" --repeat "$REPEAT" $args \
    > "logs/dev2_${variant}.out" 2>&1 || echo "FAILED $variant"
done <<LIST
full        --set generation.answer_style=[]
naive       --baseline naive --set generation.answer_style=[]
printed     --set generation.answer_style=["printed_result"]
quote       --set generation.answer_style=["quote_first"]
answer9b    --set models.answer_llm=qwen3.5:latest
calc        --set generation.answer_style=["calculator"]
LIST
echo "== done $(date +%H:%M)"
