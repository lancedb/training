# LeRobot loader throughput: LanceDB from an object store vs upstream

Reproduces the loader table in the "How to train your robot" post. Two comparisons, one table:

- **Same batches.** Record the exact batch order upstream's `StreamingLeRobotDataset` delivers at a shuffle window, replay
  that order on the LanceDB reader (`--sampler recorded`). Both sides read the same frames in the same order, so the
  comparison is the readers and nothing else. `compare_batches.py` checks the first batch is byte-identical.
- **Global shuffle.** LanceDB reading from the object store with nothing downloaded, against upstream's map-style reader on a
  local copy after the download. Both use a full random permutation over every frame.

Window = 0.05% of the dataset with a floor of 5,000 frames: 5,000 for the small sets, 13,815 for DROID.

## Datasets

Public Lance copies live in the Hugging Face Storage Bucket `hf://buckets/lance-format/lerobot-bench/<name>-lance`
(converted from the `lerobot/<name>` Hub datasets with `lerobot-lance-convert`, videos byte-identical to the source):
`koch_pick_place_5_lego`, `pusht`, `aloha_static_cups_open`, `roboturk`, `aloha_mobile_cabinet`, `droid_1.0.1`
(plus `berkeley_rpt`, `toto`, `berkeley_autolab_ur5`, `soarm101-feeding-nuts`, which are left out of the table because
their metadata lists frames the videos do not have; `lerobot-lance-doctor` reports this).

## Setup

```bash
git clone https://github.com/huggingface/lerobot && cd lerobot && uv sync --locked --extra lancedb   # Lance reader (main after #4565)
# streaming column: upstream main with huggingface/lerobot#4342 merged (multi-threaded decode), until it lands in main
export HF_TOKEN=...            # buckets + streaming read the Hub
export LEROBOT_DIR=~/lerobot STREAMING_DIR=~/lerobot-streaming
```

## Run

```bash
./run_table.sh                       # all six datasets, 8 workers, batch 64, 100 timed batches after 5 warm-up, 2 reps
./run_table.sh koch_pick_place_5_lego pusht
LANCE_ROOT=s3://my-bucket/lerobot ./run_table.sh   # any object store the Lance reader supports; AWS creds from the env
python3 make_table.py results/run_*.json
```

Each cell runs in its own process and appends one JSON row to `results/`. `orders/` holds the recorded batch orders the
post used (`order_new_<dataset>_w<window>.json`), so the same-batches cells can be replayed without re-recording.

## What the post was measured on

- **Box:** AWS `c5a.8xlarge`, 32 vCPU (AMD EPYC 7R32), 62 GB RAM, 10 Gbps, us-east-2, same region as the S3 bucket the Lance
  cells read from. Streaming DROID at the 13,815 window needs about 110 GB of RAM, so its two cells ran on a 256 GB box
  (40 vCPU Xeon 8352Y, 2x H100) that scores identically to the c5a on upstream's reader; the recorded order was replayed on the c5a.
- **Software:** Python 3.12, torch 2.11.0, torchcodec 0.11.1, ffmpeg 8.0.1, lancedb 0.37.1, lerobot at the head of
  huggingface/lerobot#4565 (`14bcd014`) for the Lance cells and upstream main + huggingface/lerobot#4342 for the streaming column.
- **Settings:** 8 loader workers, batch 64, seed 0 (global shuffle), seed 42 (streaming), tolerance 5 ms, Lance decoder cache 256.

## Expected numbers (samples/s) and their noise

| dataset | same batches: LanceDB | streaming | global: LanceDB | upstream local |
|---|---|---|---|---|
| DROID (13,815 window) | 1,180 | 678 | 257 | 224 |
| roboturk | 799 | 156 | 1,074 | 983 |
| aloha_mobile_cabinet | 759 | 72 | 693 | 573 |
| koch_pick_place_5_lego | 687 | 59 | 876 | 526 |
| pusht | 5,455 | 713 | 5,508 | 4,224 |
| aloha_static_cups_open | 599 | 52 | 575 | 483 |

Small datasets repeat within about 5%. DROID cells are bimodal by about 15% run to run, and DROID from an object store is
bound by the NIC (about 3 MB per shuffled sample at 8 workers), so a different region or a faster link moves the global-shuffle
column. Streaming numbers depend on the CDN path to the Hub. Reading a bucket sustains roughly 50 to 100 samples/s per machine
before the Hub CDN rate-limits (HTTP 429); the small datasets and windowed orders stay well below that.

## Files

- `bench_loader.py` – one measurement per process; backends `s3` (any object-store root), `bucket` (`hf://buckets/...`),
  `hub` (upstream map-style from the local copy), `stream` (upstream streaming); samplers `global`, `reservoir`, `recorded`.
- `record_stream_order.py` – runs the streaming reader with the harness's settings, records the batch order, times it.
- `compare_batches.py` – replays a recorded order on the Lance reader and asserts the batches are identical.
- `reservoir_sampler.py` – emulation of the streaming reader's order, only used when an order cannot be recorded.
- `make_table.py` – aggregates result files into the table above.
