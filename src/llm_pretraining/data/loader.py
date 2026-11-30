"""Read context windows from the shards written by ``pack_dataset``.

Training order is a function of (seed, epoch) alone: the windows of an epoch
are visited in one seeded permutation, and update ``s`` always uses positions
``[s * windows_per_update, (s + 1) * windows_per_update)`` of it. The data seen
at a given step therefore does not depend on the number of GPUs, the
micro-batch size, or whether the run was resumed.
"""

import json
from pathlib import Path

import numpy as np
import torch


class WindowReader:
    """Random access to the windows of one split. Window ``i`` is T + 1 tokens."""

    def __init__(self, directory: str | Path, split: str):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.context_length = self.manifest["context_length"]
        shards = self.manifest["splits"][split]["shards"]
        self.shards = [np.memmap(directory / s["file"], dtype=np.uint16, mode="r") for s in shards]
        # first_window[k] is the index of shard k's first window.
        self.first_window = np.concatenate(([0], np.cumsum([s["windows"] for s in shards])))
        self.n_windows = int(self.first_window[-1])

    def read(self, window_ids: np.ndarray) -> torch.Tensor:
        """Return a (len(window_ids), T + 1) tensor of token IDs."""
        T = self.context_length
        out = np.empty((len(window_ids), T + 1), dtype=np.uint16)
        shard_of = np.searchsorted(self.first_window, window_ids, side="right") - 1
        for row, (window, shard) in enumerate(zip(window_ids, shard_of, strict=True)):
            start = (int(window) - int(self.first_window[shard])) * T
            out[row] = self.shards[shard][start : start + T + 1]
        return torch.from_numpy(out.astype(np.int64))


class TrainingOrder:
    """Maps a position in the training run to a window, reshuffling every epoch."""

    def __init__(self, n_windows: int, seed: int):
        self.n_windows = n_windows
        self.seed = seed
        self._epoch = -1
        self._permutation = None

    def _epoch_permutation(self, epoch: int) -> np.ndarray:
        if epoch != self._epoch:
            rng = np.random.default_rng([self.seed, epoch])
            self._permutation = rng.permutation(self.n_windows)
            self._epoch = epoch
        return self._permutation

    def window_ids(self, start: int, count: int) -> np.ndarray:
        """Windows at run positions ``start .. start + count - 1``."""
        ids = np.empty(count, dtype=np.int64)
        for i, position in enumerate(range(start, start + count)):
            epoch, index = divmod(position, self.n_windows)
            ids[i] = self._epoch_permutation(epoch)[index]
        return ids
