"""`label.py` on an NVIDIA GPU: `python -m cohere_dflash.cuda.label {2b,nano} SPLIT [PACK ...]`.

Writes the same files, without the CTC paths that only the baseline needs. Finished packs are skipped.
"""

import argparse
import io
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import torch

from ..clean import problem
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
def label(target, split, pack, pool, root=Path("data"), frames=14000, most=256):
    src, dst = root / "audio" / split / pack, root / "features" / target.name / split / pack
    if dst.with_suffix(".jsonl").exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in open(src.with_suffix(".jsonl"))]
    audio = src.with_suffix(".bin").read_bytes()
    out, pos, start, rng, dev = [], 0, time.time(), random.Random(pack), target.device
    dropped = Counter()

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
            prompts = {}
            for mode in MODES:
                langs = [None if rng.random() < 0.25 else rows[i]["lang"] for i in group]
                prompts[mode] = [target.prompt(x, mode) for x in langs]
            limit = min(int(max(rows[i]["seconds"] for i in group) * 12) + 24, 448)
            # Every mode in one batch: the time goes by the number of steps.
            k = len(MODES)
            both = greedy(target, seen.repeat(k, 1, 1), lengths.repeat(k),
                          torch.tensor([p for m in MODES for p in prompts[m]], device=dev), limit)
            tokens = {m: both[j * len(group) : (j + 1) * len(group)] for j, m in enumerate(MODES)}
            q, s, lengths = q.cpu().numpy(), s[..., 0].cpu().numpy(), lengths.tolist()
            for b, i in enumerate(group):
                if any(t[b][-1] != EOS or len(t[b]) < 3 for t in tokens.values()):
                    dropped["cut off or empty"] += 1
                    continue
                if rows[i]["source"] == "yodas":
                    why = problem(target.tokenizer.decode(tokens["verbatim"][b]), rows[i]["lang"], rows[i]["seconds"])
                    if why:
                        dropped[why] += 1
                        continue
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
    kept = sum(r["seconds"] for r in out)
    print(f"{target.name} {split}/{pack}: kept {len(out)}/{len(rows)} clips, {kept / 3600:.2f}/{seconds / 3600:.2f} h, "
          f"{seconds / took:.0f}x real time, dropped {dict(dropped)}", flush=True)


def memory():
    return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0


def claim(target, split, pack):
    """Whether this process may label the pack; others skip it from now on."""
    p = Path("data/claims", target, f"{split}-{pack}")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        p.touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def watch(target, pool, frames):
    """Label packs as they arrive and delete their audio, until data/collected exists and none is left."""
    while True:
        last, idle = Path("data/collected").exists(), True
        ready = Path("data/audio").glob("*/*.jsonl")
        for f in sorted(ready, key=lambda f: (f.parent.name == "train", f.stat().st_mtime)):
            split, pack = f.parent.name, f.stem
            if f.with_suffix(".bin").exists() and claim(target.name, split, pack):
                while True:
                    try:
                        label(target, split, pack, pool, frames=frames)
                        break
                    except torch.OutOfMemoryError:
                        frames = frames * 2 // 3
                        torch.cuda.empty_cache()
                        print(f"out of GPU memory: now {frames} frames a batch", flush=True)
                f.with_suffix(".bin").unlink()
                idle = False
        if idle and last:
            return
        if idle:
            time.sleep(3)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("target")
    a.add_argument("split", nargs="?")
    a.add_argument("packs", nargs="*")
    a.add_argument("--watch", action="store_true", help="label every split as it arrives, then delete the audio")
    a.add_argument("--share", type=float, default=1.0, help="part of the GPU's memory to use")
    a = a.parse_args()
    target, frames = Target(a.target), int(memory() * a.share * 2100)
    with ThreadPoolExecutor(6) as pool:
        if a.watch:
            watch(target, pool, frames)
        else:
            for f in sorted(Path("data/audio", a.split).glob("*.jsonl")):
                if not a.packs or f.stem in a.packs:
                    label(target, a.split, f.stem, pool, frames=frames)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
