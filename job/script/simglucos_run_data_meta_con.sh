#!/usr/bin/env bash
set -euo pipefail

SEEDS=(0 1 2)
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

  run data_driven_con \
  data_driven_con\
  "$SEED" 3 JobParams.gpu=false

  run data_driven_con \
  data_driven_con\
  "$SEED" 4 JobParams.gpu=false

  run data_driven_con \
  data_driven_con\
  "$SEED" 5 JobParams.gpu=false

  run data_driven_con \
  data_driven_con\
  "$SEED" 6 JobParams.gpu=false

  run data_driven_con \
  data_driven_con\
  "$SEED" 7 JobParams.gpu=false

  run data_driven_con \
  data_driven_con\
  "$SEED" 8 JobParams.gpu=false

  run data_driven_con \
  data_driven_con\
  "$SEED" 9 JobParams.gpu=false

  wait
  echo "[DONE] seed=${SEED}"
done


echo "All patients and seeds done."
