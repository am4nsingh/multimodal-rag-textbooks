#!/usr/bin/env bash
# Runs the comparison in docs/RESULTS_AND_DECISIONS.md on both question sets.
# Each line: name, then the settings that differ from configs/default.yaml.
# About 14 minutes per line on an RTX 4060 laptop. Results: eval/runs/<set>_<name>.json
cd "$(dirname "$0")/.."
PY=${PY:-rag/Scripts/python.exe}
while read -r name settings; do
  [ -z "$name" ] && continue
  args=(); for s in $settings; do args+=(--set "$s"); done
  for set in book book_hard; do
    out="${set}_${name}"
    [ -f "eval/runs/$out.json" ] && continue   # already done; delete the file to redo it
    PYTHONIOENCODING=utf-8 "$PY" -m src.evaluation.quick_eval --questions "eval/questions_$set.json" \
      --name "$out" "${args[@]}" > "logs/eval_$out.out" 2>&1 || echo "FAILED $out"
  done
done <<'LIST'
top5          retrieval.rerank_top_k=5
top3          retrieval.rerank_top_k=3
top2          retrieval.rerank_top_k=2
top5_trim     retrieval.rerank_top_k=5 retrieval.trim_passages=true
top3_trim     retrieval.rerank_top_k=3 retrieval.trim_passages=true
no_examples   retrieval.whole_examples=false
no_rows       retrieval.table_rows=false
LIST
