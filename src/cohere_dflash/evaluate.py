"""Accept length on held-out clips: `python -m cohere_dflash.evaluate TARGET SPLIT DRAFT_DIR [--slots K]`.

The draft proposes at every token of each greedy transcript, and the accept lengths are then walked as the
decoding loop would. That equals real speculative decoding, whose output is the greedy transcript;
`--decode N` runs the real loop instead, on N clips per pack, and compares it with one-token decoding.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import gpu
from .dataset import MODES, Features
from .draft import load
from .target import Target, cross_mask


def proposals(target, draft, data, batch, slots, blocks=48):
    """For each clip, the draft's proposals after every token: [tokens, slots]."""
    bridged, lengths, ids, counts, plen = data.load(batch)
    dec, layers = target.decoder, draft.config["target_layers"]
    cross, cm = dec.cross(bridged), cross_mask(lengths, bridged.shape[1])
    hs, cache = dec(ids, cross, cm)
    parts, longest = [], int(counts.max())
    for s in range(0, longest, blocks):
        pos = plen + mx.arange(s, min(s + blocks, longest))
        n = len(pos)
        anchors = ids[:, pos]
        z = draft.hidden_packed(hs[:, pos - 1], dec.embedding(anchors), mx.broadcast_to(pos[None], anchors.shape),
                                [cache[m] for m in layers], [cross[m] for m in layers], cm, slots)
        z = z.reshape(-1, slots, z.shape[-1])
        out = draft.select(z, dec.logits(z), anchors.reshape(-1)).reshape(-1, n, slots)
        mx.eval(out)
        parts.append(np.array(out))
    return np.concatenate(parts, axis=1), counts


def walk(tokens, props):
    """Tokens committed by each verification pass, given proposals after every token."""
    i, passes, end = 0, [], len(tokens) - 1
    while i < end:
        n = 0
        for t in props[i]:
            if i + 1 + n > end or t != tokens[i + 1 + n]:
                break
            n += 1
        step = min(n + 1, end - i)
        passes.append(step)
        i += step
    return passes


def sweep(target, draft, data, counts):
    """{slots: {(pack, lang, mode): [tokens, passes]}}. The slots are causal, so one pass serves every count."""
    total = {c: defaultdict(lambda: [0, 0]) for c in counts}
    order = sorted(range(len(data.items)), key=lambda i: data.items[i][0]["frames"])
    for s in range(0, len(order), 12):
        gpu.wait()
        for mode in MODES:
            batch = [(i, mode) for i in order[s : s + 12]]
            props, _ = proposals(target, draft, data, batch, max(counts))
            for (i, _), p in zip(batch, props):
                r = data.items[i][0]
                for c in counts:
                    w = walk(r["tokens"][mode], p[:, :c])
                    e = total[c][r["pack"], r["lang"], mode]
                    e[0] += sum(w)
                    e[1] += len(w)
    return total


def evaluate(target, draft, data, slots=None):
    """{(pack, lang, mode): [tokens, passes]}"""
    slots = slots or draft.config["num_proposals"]
    return sweep(target, draft, data, [slots])[slots]


def ratio(total, source=None, lang=None, mode=None):
    """Tokens per pass over the packs that match."""
    t = [v for (pack, la, mo), v in total.items()
         if source in (None, pack.split("_")[0]) and lang in (None, la) and mode in (None, mo)]
    return sum(v[0] for v in t) / max(1, sum(v[1] for v in t))


def report(total):
    for lang in sorted({k[1] for k in total}):
        print(lang, *(f"{m} {ratio(total, lang=lang, mode=m):.2f}" for m in MODES))
    for source in sorted({k[0].split("_")[0] for k in total}):
        print(source, f"{ratio(total, source=source):.2f}")
    print("all", *(f"{m} {ratio(total, mode=m):.2f}" for m in MODES), f"{ratio(total):.3f}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("target")
    a.add_argument("split")
    a.add_argument("draft", type=Path)
    a.add_argument("--slots", type=int)
    a.add_argument("--decode", type=int, default=0)
    a.add_argument("--fp32", action="store_true", help="run --decode in FP32 rather than BF16")
    a.add_argument("--json", type=Path)
    a = a.parse_args()
    data = Features(a.target, a.split)
    if a.decode:
        dtype = mx.float32 if a.fp32 else mx.bfloat16
        return check(Target(a.target, dtype, encoder=False), load(a.draft, dtype), data, a.decode, dtype)
    target, draft = Target(a.target, encoder=False), load(a.draft)
    total = evaluate(target, draft, data, a.slots)
    report(total)
    if a.json:
        a.json.write_text(json.dumps({"/".join(k): v for k, v in total.items()}, indent=1))


def check(target, draft, data, per_pack, dtype):
    """Real speculative decoding against one-token-at-a-time greedy decoding, both unbatched."""
    from .decode import speculate
    from .target import greedy

    seen, same, n, tokens, passes = defaultdict(int), 0, 0, 0, 0
    for i, (r, _, _) in enumerate(data.items):
        if seen[r["pack"]] >= per_pack:
            continue
        seen[r["pack"]] += 1
        gpu.wait()
        for mode in MODES:
            bridged, lengths, *_ = data.load([(i, mode)], dtype)
            bridged = bridged[:, : r["frames"]]
            ref = greedy(target, bridged, lengths, mx.array([r["prompt"][mode]]))[0]
            out, accepts = speculate(target, draft, bridged, r["prompt"][mode])
            same += out == ref
            n += 1
            tokens += sum(accepts)
            passes += len(accepts)
            if out != ref:
                print("differs:", r["clip"], mode, "at token", next(
                    (j for j, (x, y) in enumerate(zip(out, ref)) if x != y), min(len(out), len(ref))))
    print(f"real loop: {same}/{n} transcripts equal greedy, accept {tokens / passes:.2f}")


if __name__ == "__main__":
    main()
