"""Spontaneous speech, joined to 20-35 s: `python -m cohere_dflash.spoken [--hours H] [NAME ...]`.

NAME is `<source>_<lang>`, such as `yodas_zh`. Only CC-BY and CC0 sources. Pieces of one recording (YODAS,
People's Speech) or one speaker (VoxPopuli) are put together. The recording's or speaker's name decides the
split, so no video, programme or speaker is in two of them. Uses the packs of `data.py`, in the working directory.
"""

import argparse
import random
import re
import tarfile
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import data

YODAS = ("espnet/yodas", "83736300c8c808580bbd989b778c9a847f32e128")
VOX = ("facebook/voxpopuli", "42f01879c780b4a2e90ec0b4f616c2ece526e4f1")
PEOPLES = ("MLCommons/peoples_speech", "f10597c5d3d3a63f8b6827701297c3afdf178272")
LANGS = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
VOX_LANGS = ("de", "en", "es", "fr", "it", "nl", "pl")      # the others are not in VoxPopuli's transcribed part
LOW, HIGH = 20.0, 34.9      # seconds of a joined clip; the target's window is 35 s
SHORT = 5.0                 # a recording's last piece may be this short
PER_GROUP = 600.0           # seconds taken from one recording or speaker
HELD_HOURS = {"dev": 0.05, "test": 0.12}


def split_of(group):
    return {0: "test", 1: "dev"}.get(zlib.crc32(group.encode()) % 20, "train")


def yodas_name(name):
    """`<video>-<index>-<start>-<end>.wav`, times in 10 ms; a video's name may contain dashes."""
    video, _, start, end = Path(name).stem.rsplit("-", 3)
    return video, int(start) / 100, int(end) / 100


def yodas(lang, seed):
    """(group, start, end, clip, bytes) of every utterance, from shards in random order."""
    from huggingface_hub import HfApi

    files = [f.path for f in HfApi().list_repo_tree(YODAS[0], f"data/{lang}000/audio", revision=YODAS[1],
                                                   repo_type="dataset") if f.path.endswith(".tar.gz")]
    random.Random(seed).shuffle(files)
    for path in files:
        for name, b in data.tar_members(YODAS, path):
            video, start, end = yodas_name(name)
            yield video, start, end, name, b


def parquet_rows(source, folder, seed):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{source[0]}@{source[1]}/{folder}/train-*.parquet"))
    rng = random.Random(seed)
    rng.shuffle(files)
    for path in files:
        with fs.open(path, block_size=32 << 20) as f:
            t = pq.ParquetFile(f)
            for g in rng.sample(range(t.num_row_groups), t.num_row_groups):
                yield t.read_row_group(g).to_pylist()


def voxpopuli(lang, seed):
    for rows in parquet_rows(VOX, lang, seed):
        by = defaultdict(list)
        for r in rows:
            if r["speaker_id"] not in (None, "None", ""):
                by[r["speaker_id"]].append(r)
        for speaker, rs in by.items():
            for r in rs:
                yield speaker, None, None, r["audio_id"], r["audio"]["bytes"]


def peoples(folder):
    """`clean` and `dirty` are CC-BY; `clean_sa` and `dirty_sa` are CC-BY-SA and are not used."""
    def read(lang, seed):
        for rows in parquet_rows(PEOPLES, folder, seed):
            rows = [(*re.fullmatch(r"(.*?)_?(\d*)\.flac", r["id"]).groups(), r) for r in rows]
            for name, i, r in sorted(rows, key=lambda x: (x[0], int(x[1] or 0))):
                yield name, None, None, f"{name}_{i}", r["audio"]["bytes"]
    return read


def joined(pieces, seed):
    """(group, clip, wave) of LOW to HIGH seconds. Real pauses are kept, up to 0.6 s."""
    rng = random.Random(seed)
    cur, size, goal, name, last, used, group = [], 0, 0.0, None, None, defaultdict(float), None

    def flush():
        nonlocal cur, size
        out = np.concatenate(cur) if size >= SHORT * 16000 else None
        cur, size = [], 0
        return out

    for g, start, end, clip, b in pieces:
        if g != group:
            if (w := flush() if cur else None) is not None:
                yield group, name, w
            group = g
        if used[g] >= PER_GROUP:
            continue
        try:
            x = data.read(b)
        except sf.LibsndfileError:
            continue
        if not data.usable(x, 0.3, HIGH):
            continue
        gap = start - last if cur and start is not None else rng.uniform(0.1, 0.6)
        pause = int(min(max(gap, 0.0), 0.6) * 16000)
        if cur and (size >= goal * 16000 or size + pause + len(x) > HIGH * 16000):
            if (w := flush()) is not None:
                yield g, name, w
        if cur:
            cur.append(np.zeros(pause, np.float32))
            size += pause
        else:
            name, goal = clip, rng.uniform(LOW, HIGH)
        cur.append(x)
        size += len(x)
        last = end
        used[g] += len(x) / 16000
    if cur and (w := flush()) is not None:
        yield group, name, w


def collect(name, read, hours):
    lang, seed = name.rsplit("_", 1)[1], zlib.crc32(name.encode())
    if (data.ROOT / "train" / name).with_suffix(".jsonl").exists():
        return
    tag = name.rsplit("_", 1)[0]
    packs = {s: data.Pack(s, name, lang, h) for s, h in (HELD_HOURS | {"train": hours}).items()}
    for group, clip, wave in joined(read(lang, seed), seed):
        p = packs[split_of(group)]
        if not p.full:
            p.add(wave, source=tag, clip=clip, speaker=group)
        if packs["train"].full:
            break
    for s in ("dev", "test", "train"):      # train last: it marks the job as done
        packs[s].close()


def jobs():
    j = {f"yodas_{lang}": yodas for lang in LANGS}
    j |= {f"vox_{lang}": voxpopuli for lang in VOX_LANGS}
    return j | {"peoples_en": peoples("clean"), "peoplesdirty_en": peoples("dirty")}


def run(name, read, hours):
    for attempt in range(4):
        try:
            return collect(name, read, hours)
        except (OSError, tarfile.TarError, EOFError) as e:
            print(f"{name}: attempt {attempt}: {e!r}", flush=True)
            time.sleep(10)
    raise SystemExit(f"{name}: gave up")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--hours", type=float, default=7)
    a = a.parse_args()
    todo = {k: v for k, v in jobs().items() if not a.names or k in a.names}
    with ThreadPoolExecutor(8) as pool:
        for f in [pool.submit(run, k, v, a.hours) for k, v in todo.items()]:
            f.result()


if __name__ == "__main__":
    main()
