#!/usr/bin/env python3
"""Replay a recorded streaming order on the Lance reader and check the batches are the same data."""
import argparse, json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_loader import delta_ts, RecordedSampler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", required=True); p.add_argument("--root", required=True)
    p.add_argument("--recorded", required=True, help="prefix written by record_stream_order.py")
    p.add_argument("--tolerance-s", type=float, default=0.005); p.add_argument("--num-workers", type=int, default=2)
    a = p.parse_args()
    rec = json.loads(Path(a.recorded + ".json").read_text()); saved = torch.load(a.recorded + ".pt")
    meta = LeRobotDatasetMetadata(a.repo_id, root=a.root)
    ds = LeRobotDataset(a.repo_id, root=a.root, delta_timestamps=delta_ts(meta), return_uint8=True, tolerance_s=a.tolerance_s)
    bs = len(rec["batches"][0])
    dl = DataLoader(ds, batch_size=bs, sampler=RecordedSampler(rec["batches"][:len(saved)]), num_workers=a.num_workers,
                    multiprocessing_context="spawn", drop_last=True)
    worst = {}
    for got, want in zip(dl, saved):
        assert got["index"].tolist() == want["index"].tolist(), "batch order differs"
        for k, v in want.items():
            if not torch.is_tensor(v) or k not in got:
                continue
            g = got[k]
            if v.dtype == torch.uint8 or g.dtype == torch.uint8:
                d = (g.float() - v.float()).abs().max().item()
            else:
                d = (g.float() - v.float()).abs().max().item()
            worst[k] = max(worst.get(k, 0.0), d)
    for k, d in sorted(worst.items()):
        print(f"  {k:40s} max abs diff {d:g}")
    print(f"compared {len(saved)} batches x {bs}: identical order; "
          f"{'identical data' if all(d == 0 for d in worst.values()) else 'see diffs above'}")


if __name__ == "__main__":
    main()
