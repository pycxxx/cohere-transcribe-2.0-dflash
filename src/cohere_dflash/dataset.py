"""Labelled features from `label.py`, as padded batches."""

import json
import random
from pathlib import Path

import numpy as np

MODES = ("verbatim", "clean")
OVERLAP = Path("data/overlap.json")     # test clips whose sentence is also in training; see overlap.py


def rows(target: str, split: str, root=Path("data/features")):
    """The labels alone."""
    for f in sorted((root / target / split).glob("*.jsonl")):
        for line in open(f):
            yield json.loads(line) | {"pack": f.stem}


class Features:
    def __init__(self, target: str, split: str, packs=None, root=Path("data/features"), overlap=False):
        self.items = []
        drop = set()
        if split == "test" and not overlap:
            if not OVERLAP.exists():
                raise SystemExit(f"{OVERLAP} is missing: run `python -m cohere_dflash.overlap {target}` first")
            drop = {tuple(x) for x in json.loads(OVERLAP.read_text())}
        if split == "spon":     # the cloud run's test packs: spontaneous sources only
            drop = {tuple(x) for x in json.loads(Path("data/overlap_spon.json").read_text())}
        for f in sorted((root / target / split).glob("*.jsonl")):
            if split == "spon" and f.stem.split("_")[0] in ("cv", "fleurs", "mls"):
                continue
            if packs and f.stem not in packs or not f.stat().st_size:
                continue
            feat = np.memmap(f.with_suffix(".feat"), np.int8, "r").reshape(-1, 1024)
            scale = np.fromfile(f.with_suffix(".scale"), np.float32)
            for line in open(f):
                r = json.loads(line)
                r["pack"] = f.stem
                if (f.stem, r["clip"]) in drop:
                    continue
                self.items.append((r, feat, scale))

    def batches(self, seed: int, frames=5000, most=32):
        """One epoch: every clip once, in one of the two modes, batched by length."""
        rng = random.Random(seed)
        order = list(range(len(self.items)))
        rng.shuffle(order)
        out = []
        for s in range(0, len(order), 1024):
            part = sorted(order[s : s + 1024], key=lambda i: self.items[i][0]["frames"])
            cur = []
            for i in part:
                if cur and ((len(cur) + 1) * self.items[i][0]["frames"] > frames or len(cur) == most):
                    out.append(cur)
                    cur = []
                cur.append(i)
            out.append(cur)
        rng.shuffle(out)
        return [[(i, rng.choice(MODES)) for i in b] for b in out]

    def arrays(self, batch):
        """int8 frames [B, T, D], their scales [B, T, 1], frame counts, ids [B, N] (prompt then tokens, padded
        with 2), token counts, prompt size"""
        rows = [self.items[i] for i, _ in batch]
        t = -(-max(r["frames"] for r, _, _ in rows) // 32) * 32
        q = np.zeros((len(rows), t, 1024), np.int8)
        s = np.zeros((len(rows), t, 1), np.float32)
        for b, (r, feat, scale) in enumerate(rows):
            a, n = r["frame"], r["frames"]
            q[b, :n], s[b, :n, 0] = feat[a : a + n], scale[a : a + n]
        seqs = [r["prompt"][m] + r["tokens"][m] for (r, _, _), (_, m) in zip(rows, batch)]
        width = -(-max(map(len, seqs)) // 32) * 32
        ids = np.full((len(rows), width), 2, np.int32)
        for b, x in enumerate(seqs):
            ids[b, : len(x)] = x
        plen = len(rows[0][0]["prompt"][MODES[0]])
        return q, s, np.array([r["frames"] for r, _, _ in rows]), ids, np.array([len(x) - plen for x in seqs]), plen

    def load(self, batch, dtype=None):
        """bridged [B, T, D], frame counts, ids, token counts, prompt size, for MLX"""
        import mlx.core as mx

        q, s, frames, ids, counts, plen = self.arrays(batch)
        bridged = (mx.array(q).astype(mx.float32) * mx.array(s)).astype(dtype or mx.bfloat16)
        return bridged, mx.array(frames), mx.array(ids), counts, plen
