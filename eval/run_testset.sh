#!/usr/bin/env bash
# The test set's one run (eval/testset/README.md): the final pipeline (L6) and, for scale,
# naive RAG (L0), once each on both books. Index both books first (scripts/index_pdf.py).
# Results: eval/runs/test_<book>_<step>_r1.json; summary: python eval/report.py --sets test
#
#   bash eval/run_testset.sh
cd "$(dirname "$0")/.."
PY=${PY:-rag/Scripts/python.exe}
mkdir -p logs

for book in up2 sn; do
  case $book in
    up2) PDF=books/university-physics-volume-2.pdf ;;
    sn)  PDF=books/simple-nature.pdf ;;
  esac
  while read -r rung args; do
    [ -z "$rung" ] && continue
    echo "== test_${book}_${rung} $(date +%H:%M)"
    PYTHONIOENCODING=utf-8 "$PY" -m src.evaluation.quick_eval --pdf "$PDF" \
      --questions "eval/testset/questions_${book}.json" --name "test_${book}_${rung}_r1" $args \
      > "logs/test_${book}_${rung}.out" 2>&1 || echo "FAILED test_${book}_${rung}"
  done <<LIST
L6_calc   --set generation.answer_style=["calculator"]
L0_naive  --baseline naive --set generation.answer_style=[]
LIST
done
