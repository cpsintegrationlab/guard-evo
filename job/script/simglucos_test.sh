#!/usr/bin/env bash
set -euo pipefail

SEEDS=(0)
MAX_STEPS=100000
LOG_ROOT="outputs"
PATIENT_ID='9'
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
#  run safe_residual_model_based_meta_rl_test     safe_residual_model_based_meta_rl  "$SEED" NeuralModelParams.model_mode='gaussian' # 'gaussian'
#  run safe_residual_model_based_residual_rl_test safe_residual_model_based_residual_rl  "$SEED" NeuralModelParams.model_mode='gaussian' # 'gaussian'
#  run self_paced_safe_residual_model_based_residual_rl_test self_paced_safe_residual_model_based_residual_rl  "$SEED" NeuralModelParams.model_mode='gaussian' GymParams.TaskParams.self_paced_exploration=true # 'gaussian'
#  run self_paced_safe_residual_model_based_meta_rl_test self_paced_safe_residual_model_based_meta_rl  "$SEED" NeuralModelParams.model_mode='gaussian' GymParams.TaskParams.self_paced_exploration=true # 'gaussian'

#  run sac                    sac                         "$SEED"
#  run model_based_meta          model_based_meta            "$SEED"
#  run data_driven_meta_test      data_driven_meta            "$SEED"
  run data_driven_con_test       data_driven_con             "$SEED"
#  run residual                  residual                    "$SEED"
#  run safe_meta                 safe_meta                   "$SEED"
#  run safe_residual             safe_residual               "$SEED"
  wait
  echo "[DONE] All experiments for seed=${SEED}"
done

echo "All seeds done."
