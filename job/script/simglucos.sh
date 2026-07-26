#!/usr/bin/env bash
set -euo pipefail

SEEDS=(0 1 2)
MAX_STEPS=200000
LOG_ROOT="outputs"
PATIENT_ID='0'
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
  run safe_residual_model_based_meta_rl     safe_residual_model_based_meta_rl  "$SEED" NeuralModelParams.model_mode='mse' # 'gaussian'
  run safe_residual_model_based_residual_rl safe_residual_model_based_residual_rl  "$SEED" NeuralModelParams.model_mode='mse' # 'gaussian'
  run sac                    sac                         "$SEED"
  run model_based_meta          model_based_meta            "$SEED"
  run data_driven_meta          data_driven_meta            "$SEED"
  run data_driven_con           data_driven_con             "$SEED"
  run residual                  residual                    "$SEED"
  run safe_meta                 safe_meta                   "$SEED"
  run safe_residual             safe_residual               "$SEED"
  wait
  echo "[DONE] All experiments for seed=${SEED}"
done

echo "All seeds done."
