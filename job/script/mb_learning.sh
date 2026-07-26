#!/usr/bin/env bash
set -euo pipefail

SEEDS=(0 1 2)
PATIENT_IDS=({0..9})
MAX_STEPS=200000
LOG_ROOT="outputs"

run() {
  local job=$1; shift
  local exp=$1; shift
  local seed=$1; shift
  local patient_id=$1; shift
  local extra=("$@")

  local env_name="simglucose_${patient_id}"
  local out="${LOG_ROOT}/${env_name}/${job}/seed_${seed}"

  mkdir -p "$out"
  echo "[RUN] ${job} | patient=${patient_id} | seed=${seed}"

  python job/simglucos.py \
    JobParams.job_name="$job" \
    JobParams.experiment_name="$exp" \
    JobParams.seed="$seed" \
    AgentParams.total_training_steps="$MAX_STEPS" \
    GymParams.SimulationParams.patient_id="$patient_id" \
    "${extra[@]}" \
    >"$out/stdout.log" 2>"$out/stderr.log" &
}

for PATIENT_ID in "${PATIENT_IDS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    echo "[INFO] Starting patient=${PATIENT_ID}, seed=${SEED}"

    run safe_residual_model_based_meta_rl \
        safe_residual_model_based_meta_rl \
        "$SEED" "$PATIENT_ID" \
        NeuralModelParams.model_mode='gaussian'

    run safe_residual_model_based_residual_rl \
        safe_residual_model_based_residual_rl \
        "$SEED" "$PATIENT_ID" \
        NeuralModelParams.model_mode='gaussian'

    wait
    echo "[DONE] patient=${PATIENT_ID}, seed=${SEED}"
  done
done

echo "All patients and seeds done."



#!/usr/bin/env bash
set -euo pipefail

SEEDS=(0 1 2)
PATIENT_IDS=({0..9})
MAX_STEPS=200000
LOG_ROOT="outputs"

run() {
  local job=$1; shift
  local exp=$1; shift
  local seed=$1; shift
  local patient_id=$1; shift
  local extra=("$@")

  local env_name="simglucose_${patient_id}"
  local out="${LOG_ROOT}/${env_name}/${job}/seed_${seed}"

  mkdir -p "$out"
  echo "[RUN] ${job} | patient=${patient_id} | seed=${seed}"

  python job/simglucos.py \
    JobParams.job_name="$job" \
    JobParams.experiment_name="$exp" \
    JobParams.seed="$seed" \
    AgentParams.total_training_steps="$MAX_STEPS" \
    GymParams.SimulationParams.patient_id="$patient_id" \
    "${extra[@]}" \
    >"$out/stdout.log" 2>"$out/stderr.log" &
}

for PATIENT_ID in "${PATIENT_IDS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    echo "[INFO] Starting patient=${PATIENT_ID}, seed=${SEED}"

    run self_paced_safe_residual_model_based_residual_rl \
      self_paced_safe_residual_model_based_residual_rl \
      "$SEED" "$PATIENT_ID" \
      NeuralModelParams.model_mode='gaussian' \
      GymParams.TaskParams.self_paced_exploration=true

    run self_paced_safe_residual_model_based_meta_rl \
        self_paced_safe_residual_model_based_meta_rl \
        "$SEED" "$PATIENT_ID" \
        NeuralModelParams.model_mode='gaussian' \
        GymParams.TaskParams.self_paced_exploration=true

    wait
    echo "[DONE] patient=${PATIENT_ID}, seed=${SEED}"
  done
done

echo "All patients and seeds done."
