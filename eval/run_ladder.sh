#!/usr/bin/env bash
# The evaluation ladder: from naive RAG to the full pipeline, one step at a time, each run
# REPEAT times (the answer model is not deterministic). Results: eval/runs/<set>_<rung>_r<i>.json
# Summarise with: python eval/report.py
#
#   bash eval/run_ladder.sh dev       # development set (both files), sample.pdf
#   bash eval/run_ladder.sh heldout         # frozen held-out set, the open book (the one
#                                           # out-of-the-box run, before book profiles)
#   bash eval/run_ladder.sh heldout_setup   # the same questions after the book got its profile
#   bash eval/run_ladder.sh heldout_setup L6_calc   # only the rungs named
cd "$(dirname "$0")/.."
PY=${PY:-rag/Scripts/python.exe}
REPEAT=${REPEAT:-3}
# L0-L5 are pinned to the plain answer step, so they stay the same when the default changes.
PLAIN="--set generation.answer_style=[]"
OFF="--set retrieval.exact_references=false --set retrieval.whole_examples=false --set retrieval.table_rows=false"

mode=$1; [ $# -gt 0 ] && shift
case "$mode" in
  dev)     PDF=sample.pdf; SETS="book:eval/questions_book.json book_hard:eval/questions_book_hard.json" ;;
  heldout) PDF=books/university-physics-volume-1.pdf; SETS="heldout:eval/heldout/questions_heldout.json" ;;
  heldout_setup) PDF=books/university-physics-volume-1.pdf; SETS="heldout_setup:eval/heldout/questions_heldout.json" ;;
  *) echo "usage: run_ladder.sh dev|heldout|heldout_setup"; exit 1 ;;
esac
mkdir -p logs

while read -r rung args; do
  [ -z "$rung" ] && continue
  if [ $# -gt 0 ] && [[ " $* " != *" $rung "* ]]; then continue; fi
  for pair in $SETS; do
    set_name=${pair%%:*}; questions=${pair#*:}
    PYTHONIOENCODING=utf-8 "$PY" -m src.evaluation.quick_eval --pdf "$PDF" --questions "$questions" \
      --name "${set_name}_${rung}" --repeat "$REPEAT" $args \
      > "logs/ladder_${set_name}_${rung}.out" 2>&1 || echo "FAILED ${set_name}_${rung}"
  done
done <<LIST
L0_naive         --baseline naive $PLAIN
L1_naive_parsed  --baseline naive_parsed $PLAIN
L2_structured    --set retrieval.use_bm25=false --set retrieval.use_reranker=false $OFF $PLAIN
L3_words         --set retrieval.use_reranker=false $OFF $PLAIN
L4_reranker      --set retrieval.whole_examples=false --set retrieval.table_rows=false $PLAIN
L5_full          $PLAIN
L6_calc          --set generation.answer_style=["calculator"]
LIST
