"""Faithful emulation of StreamingLeRobotDataset's batch order, used only as a fallback when an order cannot be recorded."""
import numpy as np
import torch


class ReservoirSampler(torch.utils.data.Sampler):
    """Faithful emulation of StreamingLeRobotDataset's ordering.

    That reader applies TWO levels of randomness (streaming_dataset.py:430):
      1. the dataset is split into `num_shards` CONTIGUOUS blocks, each with its own cursor,
         and every step picks one shard at random;
      2. the frame it yields goes through a reservoir of `buffer` frames.

    Emulating only (2) with a single sequential cursor is materially more pessimistic than the
    real reader: with 8 shards over 27.6M frames the cursors start ~3.45M frames apart, so a
    short run touches eight windows spread across the dataset rather than only its beginning.
    Getting this wrong overstates the penalty of a narrow buffer.

    buffer >= n is a global shuffle (sharding then makes no difference).
    """

    def __init__(self, n, buffer, seed=0, num_shards=8):
        self.n, self.buffer, self.seed = n, max(1, min(buffer, n)), seed
        self.num_shards = max(1, min(num_shards, n))

    def __len__(self):
        return self.n

    def _shard_bounds(self):
        # datasets.IterableDataset.shard() gives contiguous blocks (verified empirically).
        step = self.n // self.num_shards
        b = [(k * step, (k + 1) * step if k < self.num_shards - 1 else self.n)
             for k in range(self.num_shards)]
        return [list(x) for x in b]          # [start_cursor, end)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        cursors = self._shard_bounds()
        live = list(range(self.num_shards))
        buf = []

        def next_frame():
            """One frame from a randomly chosen live shard."""
            while live:
                k = live[rng.integers(len(live))]
                cur, end = cursors[k]
                if cur < end:
                    cursors[k][0] = cur + 1
                    return cur
                live.remove(k)
            return None

        while len(buf) < self.buffer:
            f = next_frame()
            if f is None:
                break
            buf.append(f)
        while buf:
            j = rng.integers(len(buf))
            yield int(buf[j])
            f = next_frame()
            if f is None:
                buf.pop(j)
            else:
                buf[j] = f
