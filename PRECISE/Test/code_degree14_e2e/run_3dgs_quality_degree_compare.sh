#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/PRECISE/Test"
PATCH_DIR="$TEST_DIR/code_degree14_e2e"
RESULT_ROOT="${RESULT_ROOT:-}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

MANIFEST="$TEST_DIR/subjects_3dgs_4.json"

if [[ -z "$RESULT_ROOT" ]]; then
  RESULT_ROOT="$TEST_DIR/results/e2e_degree14_quality_${TIMESTAMP}"
fi
if [[ -e "$RESULT_ROOT" ]]; then
  echo "Result root already exists: $RESULT_ROOT" >&2
  exit 1
fi
REFERENCE_DIR="${REFERENCE_DIR:-$RESULT_ROOT/reference/3dgs}"

mkdir -p "$RESULT_ROOT"

cd "$ROOT_DIR"

if [[ ! -f "$REFERENCE_DIR/reference_summary.json" ]]; then
  echo "=== Building plaintext 3DGS reference: $REFERENCE_DIR ==="
  python3 -u "$TEST_DIR/code/run_plaintext_3dgs_reference.py" \
    --manifest "$MANIFEST" \
    --output_dir "$REFERENCE_DIR" \
    --seed 42 \
    --device cuda
fi

COMMON_ARGS=(
  --manifest "$MANIFEST"
  --reference_dir "$REFERENCE_DIR"
  --relu_method millionaire
  --softmax_method rk2
  --softmax_rk2_iter 8
  --gelu_rk8_compare_bitwidth 32
  --precision_bits 16
  --seed 42
  --use_cuda
)

run_case() {
  local method="$1"
  local out_dir="$RESULT_ROOT/$method"
  echo "=== 3DGS quality run: $method ==="
  python3 -u "$PATCH_DIR/run_private_3dgs_task_degree_compare.py" \
    "${COMMON_ARGS[@]}" \
    --gelu_method "$method" \
    --config_id "3dgs_${method}_mainline" \
    --output_dir "$out_dir"
  test -f "$out_dir/result.json"
}

run_case rk8
run_case degree14

python3 - "$RESULT_ROOT" <<'PY'
import json
import os
import sys

root = sys.argv[1]
rows = []
for method in ("rk8", "degree14"):
    path = os.path.join(root, method, "result.json")
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows.append({
        "method": method,
        "runtime_seconds": payload["runtime_seconds"],
        "comm_bytes": payload["comm_bytes"],
        "comm_rounds": payload["comm_rounds"],
        "psnr_vs_gt": payload["psnr_vs_gt"],
        "ssim_vs_gt": payload["ssim_vs_gt"],
        "task_deg": payload["task_deg"],
    })

summary_path = os.path.join(root, "summary.json")
with open(summary_path, "w", encoding="utf-8") as handle:
    json.dump({"rows": rows}, handle, indent=2)
print(json.dumps({"summary_path": summary_path, "rows": rows}, ensure_ascii=False, indent=2))
PY

echo "3DGS quality results written to: $RESULT_ROOT"
