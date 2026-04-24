#!/usr/bin/env bash
# =============================================================================
# Run all eval scripts sequentially. Each writes to experiments/eval/<config>-<ts>/
# and appends an entry to experiments/eval/experiments.jsonl for comparison.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

echo "### [1/10] IR document · MVP 1 best config (hybrid k=10 + mini) ###"
./ir_mvp1.sh

echo ""
echo "### [2/10] IR document · simple k=5 · section_table ###"
./ir_baseline.sh

echo ""
echo "### [3/10] IR document · simple k=5 · ragflow ###"
./ir_baseline_ragflow.sh

echo ""
echo "### [4/10] IR document · simple k=20 ###"
./ir_simple_k20.sh

echo ""
echo "### [5/10] IR document · hybrid k=5 ###"
./ir_hybrid_k5.sh

echo ""
echo "### [6/10] IR document · hybrid k=10 · gpt-4o ###"
./avatar_hybrid.sh

echo ""
echo "### [7/10] FinanceBench AMD · simple k=5 · section_table ###"
./financebench_amd_simple_k5.sh

echo ""
echo "### [8/10] FinanceBench AMD · simple k=5 · ragflow ###"
./financebench_amd_ragflow.sh

echo ""
echo "### [9/10] FinanceBench AMD · simple k=20 ###"
./financebench_amd_simple_k20.sh

echo ""
echo "### [10/10] FinanceBench AMD · hybrid k=5 ###"
./financebench_amd_hybrid_k5.sh

echo ""
echo "All done. See experiments/eval/ for results."
