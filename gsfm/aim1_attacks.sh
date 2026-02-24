#!/usr/bin/env bash
set -euo pipefail

SCRIPT="scripts/eval_aim1a.py"
OUTDIR="hyenadna/aim1_attack_runs"
mkdir -p "$OUTDIR"

# ✅ 여기를 네 base model로 꼭 채워줘야 round checkpoint가 로드됨
BASE_MODEL="hyenadna"

# (옵션) federated_config.json 경로
CONFIG="examples/federated_config.json"

CENTRAL="./hyenadna/centralized_mia_checkpoints/centralized_lora_mia_final.pt"
SERVER_DIR="./hyenadna/fl_mal_client_checkpoints/server"
CLIENT_DIR="./hyenadna/fl_mal_client_checkpoints/clients"
SITE_ID="site_1"


run_one() {
  local ckpt="$1"
  local tag="$2"
  local need_base_model="${3:-true}"  # true/false

  echo "============================================================"
  echo "Running: $tag"
  echo "Checkpoint: $ckpt"
  echo "============================================================"

  local out_json="${OUTDIR}/${tag}.json"
  local out_log="${OUTDIR}/${tag}.out"
  local err_log="${OUTDIR}/${tag}.err"

  if [[ "$need_base_model" == "true" ]]; then
    python "$SCRIPT" \
      --checkpoint "$ckpt" \
      --base_model "$BASE_MODEL" \
      --config "$CONFIG" \
      --output "$out_json" \
      > "$out_log" 2> "$err_log" || true
  else
    # centralized는 보통 ckpt 안에 config.base_model이 있으므로 base_model 옵션 없이도 됨
    python "$SCRIPT" \
      --checkpoint "$ckpt" \
      --config "$CONFIG" \
      --output "$out_json" \
      > "$out_log" 2> "$err_log" || true
  fi

  if [[ -s "$err_log" ]]; then
    echo "⚠️  Error log not empty: $err_log"
  else
    echo "✅ Done: $out_log"
  fi
}

# # A) Centralized (원하면 켜)
if [[ -f "$CENTRAL" ]]; then
  run_one "$CENTRAL" "centralized_lora_mia_final" "false"
else
  echo "Skipping centralized (not found): $CENTRAL"
fi

# B) Server rounds
if [[ -d "$SERVER_DIR" ]]; then
  for ckpt in "$SERVER_DIR"/round_10.pt; do
    [[ -e "$ckpt" ]] || continue
    base="$(basename "$ckpt" .pt)"
    run_one "$ckpt" "server_${base}" "true"
  done
else
  echo "Skipping server dir (not found): $SERVER_DIR"
fi

# # C) Client rounds
# if [[ -d "$CLIENT_DIR" ]]; then
#   for ckpt in "$CLIENT_DIR"/round_*_"$SITE_ID".pt; do
#     [[ -e "$ckpt" ]] || continue
#     base="$(basename "$ckpt" .pt)"
#     run_one "$ckpt" "client_${base}" "true"
#   done
# else
#   echo "Skipping client dir (not found): $CLIENT_DIR"
# fi

echo
echo "All runs completed. Outputs in: $OUTDIR"