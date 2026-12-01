"""
Infinite training stream for GPU runs.

Workers sample artifacts on CPU while the GPU trains. The follower's mixture
weights and the oracle's discovered templates live in shared-memory tensors,
so the leader can change the training distribution mid-epoch without
restarting workers (required for --lp-every re-solving).

Linux fork start method: the trace bank is loaded once in the parent and
shared copy-on-write with the workers.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .artifacts import P_DIM, sample_item, template_from_point

MAX_ORACLE = 32


class MixtureState:
    """Shared state: weights over [catalogue + oracle templates]."""

    def __init__(self, n_cat: int):
        self.n_cat = n_cat
        self.weights = torch.zeros(n_cat + MAX_ORACLE).share_memory_()
        self.points = torch.zeros(MAX_ORACLE, P_DIM).share_memory_()
        self.n_oracle = torch.zeros(1, dtype=torch.int64).share_memory_()
        self.version = torch.zeros(1, dtype=torch.int64).share_memory_()

    def set_weights(self, w):
        w = torch.as_tensor(np.asarray(w, np.float32))
        self.weights.zero_(); self.weights[:len(w)] = w
        self.version += 1

    def add_point(self, p) -> int:
        k = int(self.n_oracle)
        if k >= MAX_ORACLE:
            raise RuntimeError("oracle template slots exhausted (raise MAX_ORACLE)")
        self.points[k] = torch.as_tensor(np.asarray(p, np.float32))
        self.n_oracle += 1
        return k


class ArtifactStream(IterableDataset):
    def __init__(self, bank, catalogue, state: MixtureState, split="train", crop=None,
                 label="seltmann", seed=0):
        self.bank, self.cat, self.state = bank, list(catalogue), state
        self.split, self.crop, self.label, self.seed = split, crop, label, seed

    def _templates(self, cache):
        n = int(self.state.n_oracle)
        while len(cache) < n:
            k = len(cache)
            cache.append(template_from_point(self.state.points[k].numpy(), name=f"oracle{k}"))
        return self.cat + cache

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng([self.seed, wid])
        cache = []
        while True:
            tpls = self._templates(cache)
            w = self.state.weights[:len(tpls)].numpy().astype(np.float64)
            w = w / w.sum()
            j = int(rng.choice(len(tpls), p=w))
            x, m, _ = sample_item(self.bank, tpls[j], self.split, rng, self.crop, self.label)
            yield torch.from_numpy(x)[None], torch.from_numpy(m)[None], j
