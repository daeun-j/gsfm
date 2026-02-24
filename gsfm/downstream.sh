#!/usr/bin/env bash
set -euo pipefail

# -----------------------
# EDIT THESE
# -----------------------
SCRIPT="scripts/eval_downstream.py"   # ✅ 너가 만든 downstream eval 파이썬 파일 경로
BASE_MODEL="hyenadna-medium"  # ✅ round ckpt 로드에 필요
DEVICE="cuda"
CACHE_DIR=""   # 예: "/root/.fl_gfm/downstream_data" (비우면 스크립트 default)
OUTDIR="outputs/downstream_sweep"
mkdir -p "$OUTDIR"

CENTRAL="./hyenadna-medium/centralized_mia_checkpoints/centralized_lora_mia_final.pt"
SERVER_DIR="./hyenadna-medium/fl_mal_defenses_checkpoints/none/server"
CLIENT_DIR="./hyenadna-medium/fl_mal_defenses_checkpoints/none/clients"
SITE_ID="site_1"

# LoRA override (필요 없으면 주석)
# LORA_FLAGS="--lora_enabled --lora_rank 8 --lora_alpha 16"
LORA_FLAGS=""

# -----------------------
# RUNNER
# -----------------------
run_one() {
  local ckpt="$1"
  local tag="$2"
  local need_base_model="${3:-true}"  # true/false
  local run_base="${4:-false}"  # true/false

  echo "============================================================"
  echo "Running: $tag"
  echo "Checkpoint: $ckpt"
  echo "============================================================"

  local out_json="${OUTDIR}/${tag}.json"
  local out_log="${OUTDIR}/${tag}.out"
  local err_log="${OUTDIR}/${tag}.err"

  # cache flag optional
  local cache_args=()
  if [[ -n "${CACHE_DIR}" ]]; then
    cache_args=(--cache_dir "${CACHE_DIR}")
  fi

  if [[ "$need_base_model" == "true" ]]; then
    python "$SCRIPT" \
      --checkpoint "$ckpt" \
      --base_model "$BASE_MODEL" \
      --device "$DEVICE" \
      --output "$out_json" \
      --run_base "$run_base" \
      "${cache_args[@]}" \
      $LORA_FLAGS \
      > "$out_log" 2> "$err_log" || true
  else
    # centralized ckpt는 보통 config에 base_model이 있으므로 base_model 없이 실행 가능
    python "$SCRIPT" \
      --checkpoint "$ckpt" \
      --device "$DEVICE" \
      --output "$out_json" \
      --run_base "$run_base" \
      "${cache_args[@]}" \
      $LORA_FLAGS \
      > "$out_log" 2> "$err_log" || true
  fi

  if [[ -s "$err_log" ]]; then
    echo "⚠️  Error log not empty: $err_log"
  else
    echo "✅ Done: $out_json"
  fi
}

# -----------------------
# A) Centralized + base model
# -----------------------
# if [[ -f "$CENTRAL" ]]; then
#   run_one "$CENTRAL" "centralized_base" "false" "true"
# else
#   echo "Skipping centralized (not found): $CENTRAL"
# fi

# # -----------------------
# # A') Centralized
# # -----------------------
# if [[ -f "$CENTRAL" ]]; then
#   run_one "$CENTRAL" "centralized_lora_mia_final" "false" "false"
# else
#   echo "Skipping centralized (not found): $CENTRAL"
# fi

# # -----------------------
# # B) Server rounds
# # -----------------------
if [[ -d "$SERVER_DIR" ]]; then
  for ckpt in "$SERVER_DIR"/round_10.pt; do
    [[ -e "$ckpt" ]] || continue
    base="$(basename "$ckpt" .pt)"
    run_one "$ckpt" "server_${base}" "true" "false"
  done
else
  echo "Skipping server dir (not found): $SERVER_DIR"
fi

# -----------------------
# C) Client rounds (single site)
# -----------------------
# if [[ -d "$CLIENT_DIR" ]]; then
#   for ckpt in "$CLIENT_DIR"/round_*_"$SITE_ID".pt; do
#     [[ -e "$ckpt" ]] || continue
#     base="$(basename "$ckpt" .pt)"
#     run_one "$ckpt" "client_${base}" "true" "false"
#   done
# else
#   echo "Skipping client dir (not found): $CLIENT_DIR"
# fi

echo
echo "All runs completed. Outputs in: $OUTDIR"