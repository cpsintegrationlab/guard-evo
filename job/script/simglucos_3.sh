#!/usr/bin/env bash
set -euo pipefail

SEEDS=(1 2 3)
MAX_STEPS=100000
LOG_ROOT="outputs"
PATIENT_ID='3'
ENV_NAME='simglucose'_${PATIENT_ID}

run() {
  local job=$1; shift
  local exp=$1; shift
  local seed=$1; shift
  local extra=("$@")
  local out="${LOG_ROOT}/${ENV_NAME}/${job}/seed_${seed}"
  mkdir -p "$out"
  echo "[RUN] ${job} (seed=${seed})"
  python job/simglucos.py \
    JobParams.job_name="$job" \
    JobParams.experiment_name="$exp" \
    JobParams.seed="$seed" \
    AgentParams.total_training_steps="$MAX_STEPS" \
    GymParams.SimulationParams.patient_id="$PATIENT_ID" \
    "${extra[@]}" \
    >"$out/stdout.log" 2>"$out/stderr.log" &
}

for SEED in "${SEEDS[@]}"; do
#   launch all variants in parallel for this SEED
  run model_based      model_based     "$SEED" JobParams.gpu=false
  run base             base        "$SEED" JobParams.gpu=false
  run residual         residual    "$SEED" JobParams.gpu=false
  run simplex         simplex     "$SEED" JobParams.gpu=false
  run simplex_residual simplex_residual "$SEED"

  wait
  echo "[DONE] All experiments for seed=${SEED}"
done

echo "All seeds done."
