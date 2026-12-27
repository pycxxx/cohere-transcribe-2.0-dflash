"""Estimate decoder speedup per slot count: `python -m cohere_dflash.cost TARGET SPLIT DRAFT_DIR [JSON]`.

Times a one-token pass and a whole cycle (draft, then verification, submitted together) in MLX
(BF16, one clip, 200 audio frames, 40 cached tokens) and combines them with the accept length on SPLIT.
It is an ESTIMATE: an engine has other kernels, precisions and overheads.
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx

from . import gpu
from .dataset import Features
from .decode import draft_pass
from .draft import load
from .evaluate import ratio, sweep
from .target import Target

SLOTS = (3, 5, 7, 9, 11, 15)


def fastest(f, n=60):
    """Seconds of a run: the lower quartile, which other work on the machine disturbs least."""
    t = []
    for _ in range(n):
        gpu.wait()
        start = time.perf_counter()
        mx.eval(f())
        t.append(time.perf_counter() - start)
    return sorted(t[n // 6 :])[len(t[n // 6 :]) // 4]


def costs(target, draft, slots=SLOTS, frames=200, past=40):
    dec = target.decoder
    mx.random.seed(0)
    cross = dec.cross(mx.random.normal((1, frames, 1024)).astype(target.dtype))
    ids = mx.random.randint(300, 16000, (1, past))
    outputs = []
    _, cache = dec(ids, cross, None, outputs=outputs)
    context = draft.context_kv(draft.features(outputs))
    mx.eval(cross, cache, context)

    def target_pass(tokens, outputs=None):
        h, c = dec(tokens, cross, None, cache, outputs)
        return mx.argmax(dec.logits(h), axis=-1), c

    def cycle(s):
        props, outputs = draft_pass(target, draft, 500, past, context, cross, s)[0], []
        checked = target_pass(mx.concatenate([mx.array([[500]]), props], axis=1), outputs)
        return checked, draft.context_kv(draft.features(outputs), past)

    return {"one": fastest(lambda: target_pass(ids[:, :1])),
            "verify": {s: fastest(lambda s=s: target_pass(ids[:, : s + 1])) for s in slots},
            "cycle": {s: fastest(lambda s=s: cycle(s)) for s in slots}}


def main():
    name, split, path = sys.argv[1:4]
    target, draft = Target(name, encoder=False), load(Path(path))
    slots = [s for s in SLOTS if s <= draft.config["num_proposals"]]
    accept = {s: ratio(t) for s, t in sweep(target, draft, Features(name, split), slots).items()}
    c = costs(target, draft, slots)
    print(f"one token {c['one'] * 1e3:.2f} ms")
    rows = []
    for s in slots:
        v, both = c["verify"][s], c["cycle"][s]
        rows.append({"slots": s, "accept": accept[s], "verify_ms": v * 1e3, "cycle_ms": both * 1e3,
                     "estimated_speedup": accept[s] * c["one"] / both})
        print(" ".join(f"{k} {x:.2f}" if isinstance(x, float) else f"{k} {x}" for k, x in rows[-1].items()))
    if sys.argv[4:]:
        Path(sys.argv[4]).write_text(json.dumps({"one_token_ms": c["one"] * 1e3, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
