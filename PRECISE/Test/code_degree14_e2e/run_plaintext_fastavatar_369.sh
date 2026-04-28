#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST=$ROOT/PRECISE/Test
PATCH=$TEST/code_degree14_e2e
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$TEST/results/3dgs_subject369_plaintext_fastavatar_baseline_${TIMESTAMP}}"

cd "$ROOT"

python3 -u "$TEST/code_degree14_e2e/run_plaintext_fastavatar_direct.py" \
  --manifest "$PATCH/subjects_3dgs_369_single.json" \
  --output_dir "$RESULT_ROOT" \
  --seed 42 \
  --device cuda

python3 -u "$TEST/code_degree14_e2e/render_plaintext_fastavatar_views.py" \
  --result-root "$RESULT_ROOT" \
  --ply-path "$RESULT_ROOT/369/splats.ply"

echo "Plaintext FastAvatar baseline written to: $RESULT_ROOT"
