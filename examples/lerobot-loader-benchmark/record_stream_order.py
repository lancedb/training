#!/usr/bin/env python3
"""Record the exact batch order StreamingLeRobotDataset delivers, so the Lance reader can replay it.

Writes <out>.json (list of per-batch global frame indices) and <out>.pt (the first --save-batches
batches in full, for a content comparison). Same DataLoader settings as bench_loader.py.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_loader import delta_ts, rx_bytes
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", required=True); p.add_argument("--repo-type", default="dataset")
    p.add_argument("--buffer", type=int, default=1000); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64); p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--num-batches", type=int, default=105); p.add_argument("--save-batches", type=int, default=2)
    p.add_argument("--tolerance-s", type=float, default=0.005); p.add_argument("--mp-context", default="spawn")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--out", required=True)
    p.add_argument("--result-json", default=None, help="append a bench_loader-style result row here")
    p.add_argument("--label", default="")
    a = p.parse_args()
    meta = LeRobotDatasetMetadata(a.repo_id, repo_type=a.repo_type)
    dt = delta_ts(meta)
    # Same construction as bench_loader.py's stream backend, so the recorded order is the order those runs used.
    ds = StreamingLeRobotDataset(a.repo_id, repo_type=a.repo_type, delta_timestamps=dt, return_uint8=True,
                                 max_num_shards=a.num_workers, tolerance_s=a.tolerance_s,
                                 buffer_size=a.buffer, seed=a.seed)
    dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.num_workers, multiprocessing_context=a.mp_context,
                    persistent_workers=True, prefetch_factor=2, drop_last=True, pin_memory=True)
    order, saved = [], []

    def take(b):  # keep the order and only the first few full batches, never the whole run
        order.append([int(x) for x in b["index"]])
        if len(saved) < a.save_batches:
            saved.append({k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()})

    it = iter(dl); t = time.perf_counter(); first = next(it); ttfb = time.perf_counter() - t
    take(first)
    for _ in range(a.warmup - 1):
        take(next(it))
    t0 = time.perf_counter(); b0 = rx_bytes()
    for _ in range(a.num_batches):
        take(next(it))
    el = time.perf_counter() - t0
    n = a.num_batches * a.batch_size; mb = (rx_bytes() - b0) / 1e6
    print(f"recorded {len(order)} batches; timed {a.num_batches}: {n/el:.1f} samples/s, {mb/n:.3f} MB/sample, ttfb {ttfb:.1f}s")
    if a.result_json:
        row = dict(backend="stream", repo_id=a.repo_id, label=a.label or f"{a.repo_id.split('/')[-1]}/upstream-stream/1k/rec",
                   style="iterable", stream_buffer_size=a.buffer, batch_size=a.batch_size, num_workers=a.num_workers,
                   num_batches=a.num_batches, ttfb_s=round(ttfb, 1), seconds=round(el, 2), net_MB=round(mb, 1),
                   MB_per_sample=round(mb / n, 3), samples_per_s=round(n / el, 1), status="ok")
        rp = Path(a.result_json); rows = json.loads(rp.read_text()) if rp.exists() else []
        rows.append(row); rp.write_text(json.dumps(rows, indent=2))
    Path(a.out + ".json").write_text(json.dumps({"repo_id": a.repo_id, "buffer": a.buffer, "seed": a.seed,
                                                 "num_workers": a.num_workers, "batches": order}))
    torch.save(saved, a.out + ".pt")


if __name__ == "__main__":
    main()
