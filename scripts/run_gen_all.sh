#!/usr/bin/env bash
# Two lanes (GPUs 0,1 and 2,3); tp=4 model runs last on all four GPUs.
set -eo pipefail
. ~/rocm-env.sh
set -u
export OPENCAST_WORK="${OPENCAST_WORK:-/home/code/opencast_work}"
mkdir -p "$OPENCAST_WORK/logs"
cd "$OPENCAST_WORK"

lane0="qwen3.8-27b-iq4r flint-iq8r gemma4-31b-exl3 minicpm5-2b-iq8r"
lane1="gemma4-26b-a4b-dflash-i8 qwen3.6-35b-a3b-iq8r muse-glimmer-30b-iq4r-v4 ling-3.0-tiny-iq8r inkling-2-mini-iq4r"

(
  for m in $lane0; do
    python3 "$OPENCAST_WORK/scripts/gen_long_examples.py" "$m" --lane 0 --skip-done >> "$OPENCAST_WORK/logs/long_gen_lane0.log" 2>&1
    python3 "$OPENCAST_WORK/scripts/gen_long_vector_labels.py" "$m" --lane 0 --skip-done >> "$OPENCAST_WORK/logs/long_gen_lane0.log" 2>&1
  done
) &
pid0=$!

(
  for m in $lane1; do
    python3 "$OPENCAST_WORK/scripts/gen_long_examples.py" "$m" --lane 1 --skip-done >> "$OPENCAST_WORK/logs/long_gen_lane1.log" 2>&1
    python3 "$OPENCAST_WORK/scripts/gen_long_vector_labels.py" "$m" --lane 1 --skip-done >> "$OPENCAST_WORK/logs/long_gen_lane1.log" 2>&1
  done
) &
pid1=$!

wait "$pid0" "$pid1"

python3 "$OPENCAST_WORK/scripts/gen_long_examples.py" qwen3.8-next-flash-iqr-v4 --lane 0 --skip-done >> "$OPENCAST_WORK/logs/long_gen_lane0.log" 2>&1
python3 "$OPENCAST_WORK/scripts/gen_long_vector_labels.py" qwen3.8-next-flash-iqr-v4 --lane 0 --skip-done >> "$OPENCAST_WORK/logs/long_gen_lane0.log" 2>&1
echo "ALL_DONE $(date -Is)" >> "$OPENCAST_WORK/logs/long_gen_lane0.log"
