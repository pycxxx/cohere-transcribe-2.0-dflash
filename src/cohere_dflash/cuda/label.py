"""`label.py` on an NVIDIA GPU: `python -m cohere_dflash.cuda.label {2b,nano} SPLIT [PACK ...]`.

Writes the same files, without the CTC paths that only the baseline needs. Finished packs are skipped.
"""

import io
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import torch

from ..dataset import MODES
from .model import EOS, Target, features, greedy


def batches(rows, frames, most):
    order, out, cur = sorted(range(len(rows)), key=lambda i: rows[i]["seconds"]), [], []
    for i in order:
        if cur and ((len(cur) + 1) * rows[i]["seconds"] * 12.5 > frames or len(cur) == most):
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


@torch.inference_mode()
def label(target, split, pack, pool, root=Path("data"), most=256):
    frames = int(torch.cuda.get_device_properties(target.device).total_memory / 1e9 * 600)     # padded encoder input
    src, dst = root / "audio" / split / pack, root / "features" / target.name / split / pack
    if dst.with_suffix(".jsonl").exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in open(src.with_suffix(".jsonl"))]
    audio = src.with_suffix(".bin").read_bytes()
    out, pos, start, rng, dev = [], 0, time.time(), random.Random(pack), target.device

    def decode(i):
        r = rows[i]
        return sf.read(io.BytesIO(audio[r["offset"] : r["offset"] + r["bytes"]]), dtype="float32")[0]

    with open(dst.with_suffix(".feat"), "wb") as feat, open(dst.with_suffix(".scale"), "wb") as scale:
        for group in batches(rows, frames, most):
            mel, n = features(list(pool.map(decode, group)), dev)
            enc, lengths = target.encoder(mel.to(target.dtype), n)
            enc = target.decoder.encoder_bridge(enc).float()
            s = (enc.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-9)
            q = (enc / s).round().to(torch.int8)
            seen = (q.float() * s).to(target.dtype)      # label with what training will read
            tokens, prompts = {}, {}
            for mode in MODES:
                langs = [None if rng.random() < 0.25 else rows[i]["lang"] for i in group]
                prompts[mode] = [target.prompt(x, mode) for x in langs]
                limit = int(max(rows[i]["seconds"] for i in group) * 12) + 24
                tokens[mode] = greedy(target, seen, lengths, torch.tensor(prompts[mode], device=dev), min(limit, 448))
            q, s, lengths = q.cpu().numpy(), s[..., 0].cpu().numpy(), lengths.tolist()
            for b, i in enumerate(group):
                if any(t[b][-1] != EOS or len(t[b]) < 3 for t in tokens.values()):
                    continue        # cut off (a loop) or empty
                t = lengths[b]
                feat.write(q[b, :t].tobytes())
                scale.write(s[b, :t].tobytes())
                out.append({k: rows[i][k] for k in ("lang", "seconds", "source", "clip")} |
                           {"frame": pos, "frames": t, "prompt": {m: prompts[m][b] for m in MODES},
                            "tokens": {m: tokens[m][b] for m in MODES}})
                pos += t
    part = dst.with_suffix(".jsonl.part")
    part.write_text("".join(json.dumps(r) + "\n" for r in out))
    part.rename(dst.with_suffix(".jsonl"))
    seconds, took = sum(r["seconds"] for r in rows), time.time() - start
    print(f"{target.name} {split}/{pack}: kept {len(out)}/{len(rows)} clips, {seconds / 3600:.2f} h, "
          f"{seconds / took:.0f}x real time", flush=True)


def main():
    name, split, only = sys.argv[1], sys.argv[2], sys.argv[3:]
    target = Target(name)
    with ThreadPoolExecutor() as pool:
        for f in sorted(Path("data/audio", split).glob("*.jsonl")):
            if not only or f.stem in only:
                label(target, split, f.stem, pool)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
