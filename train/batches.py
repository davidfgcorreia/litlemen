"""Batches as a pure function of the step, so resuming needs only the step number."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class Batches:
    """Non-overlapping windows of a token file, shuffled anew each epoch.

    With `seed=None` the windows come in file order, which evaluation uses.
    """

    def __init__(self, path: Path, context: int, batch_size: int, seed: int | None):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.context, self.batch_size, self.seed = context, batch_size, seed
        self.windows = (len(self.tokens) - 1) // context
        self.per_epoch = self.windows // batch_size
        if not self.per_epoch:
            raise ValueError(f"{path} is too small for one batch")
        self._epoch, self._order = -1, np.arange(self.windows)

    def __getitem__(self, step: int) -> tuple[Tensor, Tensor]:
        epoch, index = divmod(step, self.per_epoch)
        if self.seed is not None and epoch != self._epoch:
            self._order = np.random.default_rng([self.seed, epoch]).permutation(self.windows)
            self._epoch = epoch
        chosen = self._order[index * self.batch_size : (index + 1) * self.batch_size]
        rows = [self.tokens[w * self.context : (w + 1) * self.context + 1] for w in chosen]
        batch = torch.from_numpy(np.stack(rows).astype(np.int64))
        return batch[:, :-1], batch[:, 1:]
