"""Run the frozen target over packed audio: `python -m cohere_dflash.label {2b,nano} SPLIT [PACK ...]`.

For each pack this writes `data/features/<target>/<split>/<pack>.{feat,scale,jsonl}`: the bridged encoder
output as int8 rows with one FP32 scale a frame (the drafts' and the decoder's input), and for each clip the
target's own greedy tokens in both transcript modes. A quarter of the prompts leave the language out.
Test and dev clips also get the CTC head's best path.
"""

import io
import json
import random
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

from . import gpu
from .target import EOS, Target, features, greedy

MODES = ("verbatim", "clean")


def batches(rows, frames=9000, most=48):
    """Indices grouped by length; `frames` bounds the padded encoder input in 80 ms frames."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["seconds"])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * rows[i]["seconds"] * 12.5 > frames or len(cur) == most:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


def label(target, split, pack, root=Path("data")):
    src, dst = root / "audio" / split / pack, root / "features" / target.name / split / pack
    if dst.with_suffix(".jsonl").exists():
        return 0.0
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in open(src.with_suffix(".jsonl"))]
    audio = src.with_suffix(".bin").read_bytes()
    out, pos, start = [], 0, time.time()
    rng = random.Random(pack)
    with open(dst.with_suffix(".feat"), "wb") as feat, open(dst.with_suffix(".scale"), "wb") as scale:
        for group in batches(rows):
            gpu.wait()
            waves = [sf.read(io.BytesIO(audio[r["offset"] : r["offset"] + r["bytes"]]), dtype="float32")[0]
                     for r in (rows[i] for i in group)]
            mel, n = features(waves)
            enc, lengths, ctc = target.encoder(mel.astype(target.dtype), n, ctc=split != "train")
            enc = target.decoder.encoder_bridge(enc).astype(mx.float32)
            s = mx.maximum(mx.abs(enc).max(-1, keepdims=True) / 127, 1e-9)
            q = mx.round(enc / s).astype(mx.int8)
            seen = (q.astype(mx.float32) * s).astype(target.dtype)      # label with what training will read
            tokens, prompts = {}, {}
            for mode in MODES:
                langs = [None if rng.random() < 0.25 else rows[i]["lang"] for i in group]
                prompts[mode] = [target.prompt(x, mode) for x in langs]
                limit = int(max(rows[i]["seconds"] for i in group) * 12) + 24
                tokens[mode] = greedy(target, seen, lengths, mx.array(prompts[mode]), min(limit, 448))
            q, s, lengths = np.array(q), np.array(s[..., 0]), lengths.tolist()
            ctc = np.array(ctc) if ctc is not None else None
            for b, i in enumerate(group):
                if any(t[b][-1] != EOS or len(t[b]) < 3 for t in tokens.values()):
                    continue        # cut off (a loop) or empty
                t = lengths[b]
                feat.write(q[b, :t].tobytes())
                scale.write(s[b, :t].astype(np.float32).tobytes())
                r = {k: rows[i][k] for k in ("lang", "seconds", "source", "clip")}
                r |= {"frame": pos, "frames": t, "prompt": {m: prompts[m][b] for m in MODES},
                      "tokens": {m: tokens[m][b] for m in MODES}}
                if ctc is not None:
                    r["ctc"] = ctc[b, :t].tolist()
                out.append(r)
                pos += t
            mx.clear_cache()
    with open(dst.with_suffix(".jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    hours = sum(r["seconds"] for r in rows) / 3600
    print(f"{target.name} {split}/{pack}: kept {len(out)}/{len(rows)} clips, {hours:.2f} h, "
          f"{hours * 3600 / (time.time() - start):.0f}x real time", flush=True)
    return hours


def main():
    name, split, only = sys.argv[1], sys.argv[2], sys.argv[3:]
    target = Target(name)
    for f in sorted(Path("data/audio", split).glob("*.jsonl")):
        if shutil.disk_usage(".").free < 11.5e9:
            sys.exit("less than 11.5 GB of disk left: not labelling more")
        if not only or f.stem in only:
            label(target, split, f.stem)


if __name__ == "__main__":
    main()
