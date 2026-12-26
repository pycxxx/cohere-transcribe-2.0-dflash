"""Spontaneous speech, joined to 20-35 s: `python -m cohere_dflash.spoken [--hours H] [NAME ...]`.

NAME is `<source><part>_<lang>`, such as `yodas00_zh`. Only CC-BY and CC0 sources. Pieces of one recording (YODAS,
People's Speech) or one speaker (VoxPopuli) are put together. The recording's or speaker's name decides the
split, so no video, programme or speaker is in two of them. Uses the packs of `data.py`, in the working directory.
"""

import argparse
import multiprocessing
import random
import re
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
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
HELD_PARTS = 4              # parts that also give development and test clips
TRAIN_ONLY = "train-only-"
MOST_WAITING = 40e9         # bytes of audio not labelled yet


def split_of(group):
    if group.startswith(TRAIN_ONLY):
        return "train"
    return {0: "test", 1: "dev"}.get(zlib.crc32(group.encode()) % 20, "train")


def yodas_name(name):
    """`<video>-<index>-<start>-<end>.wav`, times in 10 ms; a video's name may contain dashes."""
    video, _, start, end = Path(name).stem.rsplit("-", 3)
    return video, int(start) / 100, int(end) / 100


def shards(files, seed, part, parts):
    """This part's share of the files, in random order."""
    files = sorted(files)
    random.Random(seed).shuffle(files)
    return files[part::parts]


def yodas(lang, seed, part, parts):
    """(group, start, end, clip, bytes) of every utterance."""
    from huggingface_hub import HfApi

    files = [f.path for f in HfApi().list_repo_tree(YODAS[0], f"data/{lang}000/audio", revision=YODAS[1],
                                                   repo_type="dataset") if f.path.endswith(".tar.gz")]
    for path in shards(files, seed, part, parts):
        for name, b in data.tar_members(YODAS, path):
            video, start, end = yodas_name(name)
            yield video, start, end, name, b


def parquet_rows(source, folder, seed, part, parts):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for path in shards(fs.glob(f"datasets/{source[0]}@{source[1]}/{folder}/train-*.parquet"), seed, part, parts):
        with fs.open(path, block_size=32 << 20) as f:
            t = pq.ParquetFile(f)
            for g in random.Random(seed).sample(range(t.num_row_groups), t.num_row_groups):
                yield t.read_row_group(g).to_pylist()


def voxpopuli(lang, *share):
    for rows in parquet_rows(VOX, lang, *share):
        by = defaultdict(list)
        for r in rows:
            if r["speaker_id"] not in (None, "None", ""):
                by[r["speaker_id"]].append(r)
        for speaker, rs in by.items():
            for r in rs:
                yield speaker, None, None, r["audio_id"], r["audio"]["bytes"]


def peoples(folder):
    """`clean` and `dirty` are CC-BY; `clean_sa` and `dirty_sa` are CC-BY-SA and are not used."""
    def read(lang, *share):
        for rows in parquet_rows(PEOPLES, folder, *share):
            rows = [(*re.fullmatch(r"(.*?)_?(\d*)\.flac", r["id"]).groups(), r) for r in rows]
            for name, i, r in sorted(rows, key=lambda x: (x[0], int(x[1] or 0))):
                yield name, None, None, f"{name}_{i}", r["audio"]["bytes"]
    return read


def common_voice(remote, skip):
    """Read speech, for training only: shards after the first `skip`, without the test and development speakers."""
    def read(lang, seed, part, parts):
        code = data.CV_LANG[lang]
        held = {None, *data.cv_clients(code, "test").values(), *data.cv_clients(code, "dev").values()}
        clients = data.cv_clients(code, remote)
        n = 0
        for name, b in data.tar_members(data.CV, f"audio/{code}/{remote}/{code}_{remote}_{skip + part}.tar"):
            if clients.get(name) not in held:
                yield f"{TRAIN_ONLY}{n // 100}", None, None, name, b
                n += 1
    return read


def joined(pieces, seed, cap=PER_GROUP):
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
        if used[g] >= cap:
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


def collect(name, read, part, parts, hours, cap):
    source, lang = name.rsplit("_", 1)
    seed = zlib.crc32(f"{source.rstrip('0123456789')}_{lang}".encode())       # the same for every part
    limits = {"train": hours} | (HELD_HOURS if part < HELD_PARTS and not source.startswith("cv") else {})
    packs = {s: data.Pack(s, name, lang, h) for s, h in limits.items()}
    for group, clip, wave in joined(read(lang, seed, part, parts), seed + part, cap):
        p = packs.get(split_of(group))
        if p and not p.full:
            p.add(wave, source=source.rstrip("0123456789"), clip=clip, speaker=group)
        if packs["train"].full:
            break
    for s in sorted(packs):      # train last: it marks the job as done
        packs[s].close()


def jobs(hours=10.0):
    """{name: (reader, part, parts, hours, seconds a recording)}; names are `<source><part>_<lang>`."""
    j = {}

    def add(source, lang, read, parts, hours=hours, cap=PER_GROUP):
        for i in range(parts):
            j[f"{source}{i:02d}_{lang}"] = (read, i, parts, hours, cap)

    # Chinese and Greek have 33 and 16 archives: take all of them.
    for lang, parts in {"zh": 33, "el": 16, "en": 11, "ar": 10, "ja": 10, "ko": 10, "pt": 10, "vi": 10,
                        "de": 6, "es": 6, "fr": 6, "it": 6, "nl": 6, "pl": 6}.items():
        add("yodas", lang, yodas, parts, cap=2 * PER_GROUP if lang in ("zh", "el", "ar") else PER_GROUP)
    for lang in VOX_LANGS:
        add("vox", lang, voxpopuli, 3, cap=3 * PER_GROUP)
    add("peoples", "en", peoples("clean"), 7)
    add("peoplesdirty", "en", peoples("dirty"), 5)
    add("cvother", "zh", common_voice("other", 0), 3)
    add("cvmore", "en", common_voice("train", 2), 1)
    add("cvother", "ar", common_voice("other", 0), 1)
    # Interleaved, so an interrupted run has some of everything.
    return dict(sorted(j.items(), key=lambda x: x[1][1] / x[1][2]))


def run(name, job):
    if data.done(f"train/{name}"):
        return
    while sum(f.stat().st_size for f in data.ROOT.glob("*/*.bin")) > MOST_WAITING:
        time.sleep(5)      # the labelling is behind
    for attempt in range(6):
        try:
            return collect(name, *job)
        except Exception as e:      # the network's errors have many types
            print(f"{name}: attempt {attempt}: {e!r}"[:500], flush=True)
            time.sleep(10 * (attempt + 1))
    print(f"{name}: GAVE UP", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--hours", type=float, default=10)
    a.add_argument("--processes", type=int, default=6)
    a = a.parse_args()
    todo = {k: v for k, v in jobs(a.hours).items() if not a.names or k in a.names}
    with ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("spawn")) as pool:
        for f in [pool.submit(run_named, k, a.hours) for k in todo]:
            f.result()


def run_named(name, hours):      # the readers are closures, which do not pickle
    run(name, jobs(hours)[name])


if __name__ == "__main__":
    main()
