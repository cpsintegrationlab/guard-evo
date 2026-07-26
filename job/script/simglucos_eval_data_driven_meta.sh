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

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 0

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 1

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 2

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 3

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 4

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 5

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 6

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 7

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 8

  run data_driven_meta \
  data_driven_meta\
  "$SEED" 9

  wait
  echo "[DONE] seed=${SEED}"
done


echo "All patients and seeds done."
