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


for SEED in "${SEEDS[@]}"; do
  echo "[INFO] Starting seed=${SEED}"

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 0 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 1 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 2 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 3 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 4 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 5 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 6 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 7 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 8 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_meta_rl \
  safe_residual_model_based_meta_rl\
  "$SEED" 9 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  wait
  echo "[DONE] seed=${SEED}"
done

echo "All patients and seeds done."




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


for SEED in "${SEEDS[@]}"; do
  echo "[INFO] Starting seed=${SEED}"

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 0 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 1 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 2 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 3 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 4 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 5 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 6 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 7 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 8 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  run safe_residual_model_based_residual_rl \
  safe_residual_model_based_residual_rl\
  "$SEED" 9 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false

  wait
  echo "[DONE] seed=${SEED}"
done

echo "All patients and seeds done."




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


for SEED in "${SEEDS[@]}"; do
  echo "[INFO] Starting seed=${SEED}"

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 0 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 1 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 2 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 3 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 4 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 5 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 6 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 7 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 8 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_residual_rl \
  self_paced_safe_residual_model_based_residual_rl\
  "$SEED" 9 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  wait
  echo "[DONE] seed=${SEED}"
done

echo "All patients and seeds done."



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


for SEED in "${SEEDS[@]}"; do
  echo "[INFO] Starting seed=${SEED}"

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 0 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 1 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 2 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 3 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 4 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 5 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 6 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 7 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 8 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  run self_paced_safe_residual_model_based_meta_rl \
  self_paced_safe_residual_model_based_meta_rl\
  "$SEED" 9 NeuralModelParams.model_mode='gaussian' JobParams.gpu=false GymParams.TaskParams.self_paced_exploration=true

  wait
  echo "[DONE] seed=${SEED}"
done

echo "All patients and seeds done."




