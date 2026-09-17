#!/usr/bin/env bash
# Reproduce the loader-throughput table: LanceDB from an object store vs upstream LeRobot streaming (same batches)
# and vs upstream reading local NVMe (global shuffle). One process per cell; every cell is written to $OUT as JSON.
#
#   LANCE_ROOT=hf://buckets/lance-format/lerobot-bench   # or s3://your-bucket/prefix (needs AWS creds in env)
#   LEROBOT_DIR=~/lerobot         # checkout with the Lance reader (lerobot main after huggingface/lerobot#4565)
#   STREAMING_DIR=~/lerobot       # checkout for the streaming column (upstream main + huggingface/lerobot#4342, or main once merged)
#   HF_TOKEN=...                  # needed for buckets and for the streaming column
#   ./run_table.sh [dataset ...]  # default: all six datasets from the post
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${LANCE_ROOT:=hf://buckets/lance-format/lerobot-bench}"; : "${LEROBOT_DIR:=$HOME/lerobot}"; : "${STREAMING_DIR:=$LEROBOT_DIR}"
: "${OUT:=$HERE/results/run_$(date +%Y%m%d_%H%M).json}"; : "${WORKERS:=8}"; : "${BATCHES:=100}"; : "${REPS:=2}"; : "${DECODER_CACHE:=256}"
export MALLOC_ARENA_MAX=2
case "$LANCE_ROOT" in hf://buckets/*) BACKEND=bucket ;; *) BACKEND=s3 ;; esac
# dataset  hub-repo-id  window   (window = 0.05% of frames with a 5,000 floor)
ALL=("koch_pick_place_5_lego lerobot/koch_pick_place_5_lego 5000"
     "pusht lerobot/pusht 5000"
     "aloha_static_cups_open lerobot/aloha_static_cups_open 5000"
     "roboturk lerobot/roboturk 5000"
     "aloha_mobile_cabinet lerobot/aloha_mobile_cabinet 5000"
     "droid_1.0.1 lerobot/droid_1.0.1 13815")
WANT=("$@")
C="--mp-context spawn --batch-size 64 --num-workers $WORKERS --num-batches $BATCHES --warmup 5 --seed 0 --tolerance-s 0.005 --out $OUT"
lance()  { (cd "$LEROBOT_DIR"   && uv run python "$HERE/bench_loader.py" $C "$@" 2>&1 | grep -E "samples/s|FAILED|Killed" | head -1); }
stream() { (cd "$STREAMING_DIR" && uv run python "$HERE/bench_loader.py" $C "$@" 2>&1 | grep -E "samples/s|FAILED|Killed" | head -1); }
drop()   { sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; sleep 2; }
for spec in "${ALL[@]}"; do
  set -- $spec; ds=$1; rid=$2; w=$3
  if [ ${#WANT[@]} -gt 0 ] && [[ ! " ${WANT[*]} " =~ " $ds " ]]; then continue; fi
  root="$LANCE_ROOT/$ds-lance"; L="--backend $BACKEND --repo-id $rid --root $root --decoder-cache $DECODER_CACHE"
  echo "### $ds  window=$w  $(date +%T)"
  # 1. upstream streaming at the window, then record the exact batch order it delivers
  for r in $(seq 1 $REPS); do echo "=== $ds/upstream-stream/$w/$r"; stream --backend stream --repo-id $rid --stream-buffer-size $w --label "$ds/upstream-stream/$w/$r"; done
  ORDER="$HERE/orders/order_${ds}_w$w"
  (cd "$STREAMING_DIR" && uv run python "$HERE/record_stream_order.py" --repo-id $rid --buffer $w --num-workers $WORKERS --num-batches $BATCHES --warmup 5 --save-batches 1 --out "$ORDER" 2>&1 | grep -E "recorded|Error|Killed" | head -1)
  [ -f "$ORDER.json" ] || { echo "  no recording for $ds, skipping same-batches cells"; }
  # 2. same batches on LanceDB (identity check on the first batch, then timed replays)
  if [ -f "$ORDER.json" ]; then
    (cd "$LEROBOT_DIR" && uv run python "$HERE/compare_batches.py" --repo-id $rid --root $root --recorded "$ORDER" 2>&1 | grep -E "compared|differs" | head -1)
    for r in $(seq 1 $REPS); do echo "=== $ds/lance/recorded$w/$r"; lance $L --sampler recorded --indices-file "$ORDER.json" --label "$ds/lance/recorded$w/$r"; done
  fi
  # 3. global shuffle: LanceDB from the object store vs upstream from a local copy (downloads on first use)
  for r in $(seq 1 $REPS); do echo "=== $ds/lance/global/$r"; lance $L --label "$ds/lance/global/$r"; done
  for r in $(seq 1 $REPS); do echo "=== $ds/upstream-local/global/$r"; drop; lance --backend hub --repo-id $rid --label "$ds/upstream-local/global/$r"; done
done
echo "results: $OUT"; python3 "$HERE/make_table.py" "$OUT"
