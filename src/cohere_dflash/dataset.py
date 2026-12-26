"""Labelled features from `label.py`, as padded batches."""

import json
import random
from pathlib import Path

import mlx.core as mx
import numpy as np

MODES = ("verbatim", "clean")
OVERLAP = Path("data/overlap.json")     # test clips whose sentence is also in training; see overlap.py


class Features:
    def __init__(self, target: str, split: str, packs=None, root=Path("data/features"), overlap=False):
        self.items = []
        drop = set()
        if split == "test" and not overlap:
            if not OVERLAP.exists():
                raise SystemExit(f"{OVERLAP} is missing: run `python -m cohere_dflash.overlap {target}` first")
            drop = {tuple(x) for x in json.loads(OVERLAP.read_text())}
        for f in sorted((root / target / split).glob("*.jsonl")):
            if packs and f.stem not in packs:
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

    def load(self, batch, dtype=mx.bfloat16):
        """bridged [B, T, D], frame counts, ids [B, N] (prompt then tokens, padded with 2), token counts, prompt size"""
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
        bridged = (mx.array(q).astype(mx.float32) * mx.array(s)).astype(dtype)
        return (bridged, mx.array([r["frames"] for r, _, _ in rows]), mx.array(ids),
                np.array([len(x) - plen for x in seqs]), plen)
