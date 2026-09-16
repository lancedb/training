# 27.6 Million Frames: the code behind the post

The scripts behind the LanceDB x LeRobot post: training a VLA on DROID straight from object
storage, feature engineering and search on the table the trainer reads, a curation loop that
feeds model error back into the training set, and a closed-loop test on LIBERO of what cleaning
bad data is worth. Every number in the post that has a script behind it has that script here.

```
config/             rename map, held-out episode lists, the loop's arm definitions
curation/           Geneva UDFs (jerk score, SigLIP2 from video blobs), indexes, hybrid search, EDA
mining/             query by example: one frame in, the episodes that contain it out
eval/               held-out loss and action MAE, before/after action traces
viz/                Foxglove servers and the headless recorder behind the videos
loop/               model error -> column -> query -> training set -> better model (own README)
loader-benchmark/   DataLoader throughput harness, the shuffle-width experiment, PITFALLS (own README)
messy/              LIBERO with injected defects, three detector columns, closed-loop results (own README)
```

Post section to directory:

| section of the post | what to run |
|---|---|
| Train straight from a Hugging Face Bucket | `lerobot-train --dataset.repo_type=bucket ...` as printed in the post; see "Not in this directory yet" below |
| The GPUs stay busy, even from object storage | `loader-benchmark/train_e2e.sh` (the 10,000-step wall-clock pair), `loader-benchmark/shuffle_scope.py` (what a shuffle window costs) |
| The training table is also the index | `curation/`, `mining/`, `viz/fox_record.py` |
| Does any of this make a better robot? | `messy/run_messy.sh` |
| What the models did | `eval/`, `loop/` |

## Setup

```bash
# the Lance reader lives in lerobot itself (lerobot >= the merge of huggingface/lerobot#4363)
pip install "lerobot[smolvla,dataset,lancedb] @ git+https://github.com/huggingface/lerobot"
pip install lancedb geneva "lerobot-lancedb>=0.3.0"   # lerobot-lancedb is the converter
pip install nvidia-npp-cu12          # torchcodec links libnppicc.so.12 but doesn't declare it
export LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/npp/lib:$LD_LIBRARY_PATH

export LANCE_ROOT=s3://your-bucket/droid_1.0.1-lance   # or a local copy
export RENAME_MAP=config/rename_map.json
export HOLDOUT=config/cur_holdout.json
mkdir -p out
```

Every script writes to `out/` and reads `LANCE_ROOT`. No paths are hardcoded. Run everything from
this directory.

## Feature engineering with Geneva

Geneva adds a column to a Lance table by registering a UDF as a virtual column, then running a
distributed, checkpointed backfill. It works directly on the `.lance` table. No DataLoader, no
dataset wrapper.

```bash
python curation/geneva_score.py                        # scalar UDF: per-frame jerk from action_joint_velocity
python curation/geneva_embed_blob.py --concurrency 2   # GPU UDF: SigLIP2 frame embeddings
```

`geneva_score.py` declares in 0.016 s and backfills 610,403 rows in 16.7 s. `geneva_embed_blob.py`
is a stateful GPU UDF that pulls mp4 bytes straight out of the blob column with
`take_blobs("video_bytes", indices=[...])`, decodes with torchcodec and embeds, at 712 frames/s on
2 GPUs.

Two things that will bite you, both learned the hard way:

- **`take_blobs` is `take_blobs(column, indices=...)`**, not `(indices, column)`. Getting it
  backwards inside a `try/except` produced a run that reported "12,208 frames/s, all non-null"
  and was 100% zero vectors. Check embedding norms, not null counts.
- **Do not wrap a `LeRobotDataset` inside a Geneva UDF.** It stalls silently in a Ray actor:
  model resident, 0% GPU, no error. Read the table directly.

## Search and curation

```bash
python curation/index_search.py    # build the IVF-PQ vector index and the FTS index
python curation/hybrid_search.py   # semantic query + SQL predicate in one call
python curation/teleop_quality.py  # per-episode teleoperation quality EDA over all 27.6M rows
```

The embedding, the jerk score and the raw frames sit in one table, so a curation query is a single
vector-plus-SQL call (32.0, 27.4 and 69.0 ms across the three cases in the post) rather than a join
across a feature store, a vector database and object storage.

## Mining: find the behaviour that has no label

```bash
python mining/mine_examples.py --k 8      # one frame in, eight other episodes out
```

The query in the post is a frame captioned "move the bottom right tip of the duvet to the left".
What comes back, on pixels alone in 69 ms across 610,403 embedded frames, is a pillow on a bed, an
orange towel, pillows on two sofas and bedding, in five other rooms. None of the 8 hits share the
query's task string; 5 of 8 are the same physical behaviour.

Two details that keep the demo honest, both in the script: frame-level nearest neighbours are
dominated by temporal near-duplicates, so over-fetch and keep the best frame per episode; and
query on pixels only, so whether the returned episodes share the task string is a real check on
the embedding rather than something you asked for.

## Evaluation

```bash
python eval/eval_loss.py --out out/loss.json \
  --checkpoints early=runs/ckpt/000080/pretrained_model \
                trained=runs/ckpt/010000/pretrained_model

python eval/eval_holdout.py --episodes 226,39,130 --steps 60 --out out/per_ep.json \
  --checkpoints early=... trained=...
```

**The baseline is two checkpoints of one run, not a pretrained base.** `lerobot/smolvla_base`
carries action normalization for the SO-100 arm in degrees and has no DROID entry, so
`make_policy(cfg, ds_meta=droid_meta)` silently re-initializes its action head. Each policy then
normalizes `action` with its own statistics and the two MAEs are not in the same units. That mistake
invalidated four numbers before it was caught. `eval_loss.py` asserts both checkpoints share
`action.mean` and `action.std`, and `before_after_traces.py` aborts if the two see different ground
truth.

Measured, 80 steps vs 10,000 steps of the same run, held-out episodes only:

| metric | 80 steps | 10,000 steps | |
|---|---|---|---|
| held-out loss | 0.4777 +- 0.0438 | 0.2165 +- 0.0257 | 54.7% lower |
| action-chunk MAE | 0.5130 | 0.3706 | 27.8% lower |
| next-action MAE | 0.3259 | 0.1004 | 69.2% lower |
| episodes improved | | 48 / 48 | |

**Use a holdout that is a random sample and is excluded from training.** `config/cur_holdout.json`
is 100 episodes from the first 0.76% of DROID. It is fine for comparing two checkpoints of one run,
which is what it is used for here. It is wrong for comparing runs that saw different data: a windowed
sampler walks a contiguous region, so arms differ in how much of the eval set they trained on.
`config/scope_holdout_random.json` is 200 episodes sampled uniformly for that case; pass it to
training as `--dataset.exclude_episodes` and to eval as `--holdout`. `loader-benchmark/PITFALLS.md`
item 10 is the experiment this cost.

**Pick evaluation episodes by motion, not convenience.** Improvement correlates negatively with how
much the arm moves (r = -0.45). The episode in the post's video, 226, is at the 98th percentile of
motion, so it is harder than average.

## Foxglove recordings

```bash
# dataset playback: cameras + state/action traces, streamed from LANCE_ROOT
python viz/fox_record.py --episode-index 7 --seconds 30 --name dataset

# before/after: camera + one panel per action dimension, three series overlaid
python eval/before_after_traces.py --episode 226 --start 339 --steps 300 \
  --out out/traces.json --checkpoints early=... trained=...
python viz/fox_record.py --layout fox_layout_ba --ws-port 8766 --seconds 32 --name before_after \
  --server-cmd "python viz/fox_before_after.py --fps 10 --loops 2 --dims 0,5,6"
```

Four ways these plots come up blank, all of which cost a re-record: no `schema` on the channel;
a path of `scalars[:].value` instead of `scalars[<i>].value`; the y-axis left at its 0..1 default,
which hides negative actions; and `followingViewWidth: 0`, a zero-width live window. Recording is a
headless screenshot loop at about 1.5 fps regardless of `--fps`, so encode the frames at a rate that
matches wall time.

## The other three experiments

- **`loop/`** closes the curation loop: the base model's per-frame error becomes a column, a vector
  query around the worst frames becomes a training set, and four fine-tuning arms are compared on
  a uniform holdout. Results for three rounds are in `loop/results/`.
- **`loader-benchmark/`** is the throughput harness behind the 10,000-step wall-clock comparison and
  the shuffle-width experiment. Read its `PITFALLS.md` first: it lists ten ways this benchmark
  produced wrong numbers before it produced right ones.
- **`messy/`** breaks LIBERO in three realistic ways, finds the damage with three per-episode
  columns on an `episodes` table, and measures the cost and the recovery with closed-loop success
  rates. Every result in the post's LIBERO table is in `messy/results/`.

## Not in this directory yet

Two parts of the post were measured after this branch was last pushed from the machine that ran
them, and their scripts and raw outputs are not here:

- **Training from a Hugging Face Storage Bucket** (the post's section 01: koch_pick_place from a
  bucket on 2 GPUs, and DROID from a bucket with a windowed and a global shuffle).
- **The throughput table that replays the streaming reader's batches into Lance** (window shuffle
  vs global shuffle, six datasets, loader RAM), and the `matrix.json` files the harness writes.

Until they land, the numbers in those two places cannot be regenerated from this repository.
The rest can.

## Caveat on train/holdout splits

`--dataset.exclude_episodes` (equivalently `episodes=[...]`) is not a transparent filter on the
upstream map-style reader: excluding 100 of DROID's 95,658 episodes reported 39,966,958 frames
where the unfiltered dataset has 27,630,375, and training died within 150 to 270 s across 5 seeds.
The Lance reader gave the expected length. Not fully diagnosed. If you use a split, assert the
resulting length before trusting anything downstream.
