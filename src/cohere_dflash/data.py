"""Fetch public speech and pack it as Opus. `uv run python -m cohere_dflash.data [NAME ...]`.

Archives are streamed and never kept. Each pack is `data/audio/<split>/<source>_<lang>.{bin,jsonl}`:
the clips' OGG/Opus bytes back to back, and one JSON line per clip with its offset.
Finished packs are skipped, so the command can be run again after an interruption.
"""

import csv
import http.client
import io
import json
import os
import random
import sys
import tarfile
import tempfile
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("data/audio")
HF = "https://huggingface.co/datasets/{}/resolve/{}/{}"
FLEURS = ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
CV = ("fsicoli/common_voice_22_0", "ae911de250fe9375d08e2daa2105b671d659d446")
MLS = ("facebook/multilingual_librispeech", "2e83e61823b4c47dcbcb1980bb88601274127609")
ZEROTH = ("kresnik/zeroth_korean", "1fe937899f828af822293d05e086200946088bdf")
FLEURS_LANG = {"ar": "ar_eg", "de": "de_de", "el": "el_gr", "en": "en_us", "es": "es_419", "fr": "fr_fr",
               "it": "it_it", "ja": "ja_jp", "ko": "ko_kr", "nl": "nl_nl", "pl": "pl_pl", "pt": "pt_br",
               "vi": "vi_vn", "zh": "cmn_hans_cn"}
MLS_LANG = {"de": "german", "nl": "dutch", "fr": "french", "es": "spanish", "it": "italian",
            "pt": "portuguese", "pl": "polish"}
CV_LANG = {"en": "en", "ar": "ar", "el": "el", "ja": "ja", "vi": "vi", "zh": "zh-CN", "ko": "ko"}
MAX_S = 29.5
CODEC = os.environ.get("DFLASH_CODEC", "OPUS")      # FLAC encodes many times faster, for audio soon deleted


def url(source, path):
    return HF.format(*source, path)


class Remote(io.RawIOBase):
    """A forward-only file over HTTP that reconnects where it broke off."""

    def __init__(self, u):
        self.u, self.pos, self.r, self.size = u, 0, None, None

    def readable(self):
        return True

    def readinto(self, b):
        for i in range(12):
            try:
                if self.r is None:
                    req = urllib.request.Request(self.u, headers={"Range": f"bytes={self.pos}-"})
                    self.r = urllib.request.urlopen(req, timeout=30)
                    if self.size is None:
                        self.size = int(self.r.headers["Content-Range"].split("/")[1])
                n = self.r.readinto(b)
                if n == 0 and self.pos < self.size:
                    raise OSError("connection closed early")
                self.pos += n
                return n
            except (OSError, http.client.HTTPException):
                self.r = None
                if self.size is not None and self.pos >= self.size:
                    return 0
                time.sleep(min(30, 2 * i + 1))
        raise OSError(f"gave up on {self.u} at byte {self.pos}")


def open_url(u):
    return io.BufferedReader(Remote(u), 1 << 20)


def done(name):
    """Whether pack `<split>/<name>` is here, as audio or already labelled."""
    return (ROOT / name).with_suffix(".jsonl").exists() or any(Path("data/features").glob(f"*/{name}.jsonl"))


class Pack:
    def __init__(self, split, name, lang, hours):
        self.base = ROOT / split / name
        self.base.parent.mkdir(parents=True, exist_ok=True)
        self.bin = open(self.base.with_suffix(".bin.part"), "wb")
        self.rows, self.lang, self.limit, self.total, self.pos = [], lang, hours * 3600, 0.0, 0

    @property
    def full(self):
        return self.total >= self.limit

    def add(self, wave, **meta):
        buf = io.BytesIO()
        if CODEC == "FLAC":
            sf.write(buf, wave, 16000, format="FLAC", subtype="PCM_16")
        else:
            sf.write(buf, wave, 16000, format="OGG", subtype="OPUS")
        b = buf.getvalue()
        self.bin.write(b)
        self.rows.append({"lang": self.lang, "seconds": round(len(wave) / 16000, 3), "offset": self.pos,
                          "bytes": len(b), **meta})
        self.pos += len(b)
        self.total += len(wave) / 16000

    def close(self):
        self.bin.close()
        self.base.with_suffix(".bin.part").rename(self.base.with_suffix(".bin"))
        part = self.base.with_suffix(".jsonl.part")
        part.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        part.rename(self.base.with_suffix(".jsonl"))
        print(f"{self.base}: {len(self.rows)} clips, {self.total / 3600:.2f} h, {self.pos / 1e6:.0f} MB", flush=True)


def read(b):
    import soxr

    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    x = x.mean(1)
    return x if sr == 16000 else soxr.resample(x, sr, 16000)


def usable(x, low=1.0, high=MAX_S):
    return low * 16000 <= len(x) <= high * 16000 and np.abs(x).max() > 0.005


def tar_members(source, path):
    """The audio members of a remote tar, as (name, bytes)."""
    mode = "r|gz" if path.endswith("gz") else "r|"
    with open_url(url(source, path)) as r, tarfile.open(fileobj=r, mode=mode, bufsize=1 << 20) as t:
        for m in t:
            if m.isfile() and m.name.endswith((".wav", ".mp3")):
                yield Path(m.name).name, t.extractfile(m).read()


def fleurs(split, remote, lang, hours):
    pack = Pack(split, f"fleurs_{lang}", lang, hours)
    for name, b in tar_members(FLEURS, f"data/{FLEURS_LANG[lang]}/audio/{remote}.tar.gz"):
        x = read(b)
        if usable(x):
            pack.add(x, source="fleurs", clip=name)
        if pack.full:
            break
    pack.close()


def cv_clients(lang, tsv):
    with open_url(url(CV, f"transcript/{lang}/{tsv}.tsv")) as r:
        rows = csv.DictReader(io.TextIOWrapper(r, "utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)
        return {row["path"]: row["client_id"] for row in rows}


def common_voice(split, remotes, lang, hours, join):
    """`join`: put consecutive clips together, up to a random length, since most last 3-6 s."""
    code = CV_LANG[lang]
    held = set()
    if split == "train":
        held = set(cv_clients(code, "test").values()) | set(cv_clients(code, "dev").values())
    pack, rng, group = Pack(split, f"cv_{lang}", lang, hours), random.Random(zlib.crc32(lang.encode())), []
    goal = 0.0
    for remote, i in remotes:
        clients = cv_clients(code, remote) if remote == "other" else {}
        for name, b in tar_members(CV, f"audio/{code}/{remote}/{code}_{remote}_{i}.tar"):
            if clients.get(name) in held:
                continue
            try:
                x = read(b)
            except sf.LibsndfileError:
                continue
            if not usable(x):
                continue
            if not join:
                pack.add(x, source="cv", clip=name)
            else:
                size = sum(map(len, group)) / 16000
                if group and (size >= goal or size + len(x) / 16000 > MAX_S):
                    pack.add(np.concatenate(group), source="cv", clip=name)
                    group = []
                if not group:
                    goal = rng.uniform(1, 28)
                else:
                    group.append(np.zeros(rng.randint(1600, 9600), np.float32))
                    if sum(map(len, group)) + len(x) > MAX_S * 16000:
                        pack.add(np.concatenate(group[:-1]), source="cv", clip=name)
                        group, goal = [], rng.uniform(1, 28)
                group.append(x)
            if pack.full:
                break
        if pack.full:
            break
    pack.close()


def parquet(split, source, path, name, lang, hours, tag, seed=0):
    import pyarrow.parquet as pq

    pack = Pack(split, name, lang, hours)
    with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".parquet") as tmp:
        with open_url(url(source, path)) as r:
            while chunk := r.read(1 << 20):
                tmp.write(chunk)
        tmp.flush()
        f = pq.ParquetFile(tmp.name)
        groups = list(range(f.num_row_groups))
        random.Random(seed).shuffle(groups)
        for g in groups:
            rows = f.read_row_group(g).to_pylist()
            for row in rows:
                x = read(row["audio"]["bytes"])
                if usable(x):
                    pack.add(x, source=tag, clip=str(row.get("id") or row["audio"]["path"]),
                             speaker=str(row.get("speaker_id", "")))
                if pack.full:
                    break
            if pack.full:
                break
    pack.close()


def jobs():
    j = {}
    for lang in FLEURS_LANG:
        j[f"test/fleurs_{lang}"] = lambda s, lang=lang: fleurs(s, "test", lang, 0.12)
        j[f"dev/fleurs_{lang}"] = lambda s, lang=lang: fleurs(s, "dev", lang, 0.05)
    for lang, folder in MLS_LANG.items():
        j[f"test/mls_{lang}"] = lambda s, lang=lang, f=folder: parquet(
            s, MLS, f"{f}/test-00000-of-00001.parquet", f"mls_{lang}", lang, 0.08, "mls")
    for lang in CV_LANG:
        j[f"test/cv_{lang}"] = lambda s, lang=lang: common_voice(s, [("test", 0)], lang, 0.04, False)
    shards = {"de": 63, "nl": 48, "fr": 34, "es": 30, "it": 8, "pt": 6, "pl": 4}
    for lang, folder in MLS_LANG.items():
        j[f"train/mls_{lang}"] = lambda s, lang=lang, f=folder: parquet(
            s, MLS, f"{f}/train-00001-of-{shards[lang]:05d}.parquet", f"mls_{lang}", lang, 7, "mls")
    cv = {"en": [("train", 1)], "ar": [("train", 0)], "el": [("train", 0), ("other", 0)], "ja": [("train", 0)],
          "vi": [("train", 0), ("other", 0)], "zh": [("train", 0)]}
    for lang, remotes in cv.items():
        j[f"train/cv_{lang}"] = lambda s, lang=lang, r=remotes: common_voice(s, r, lang, 7, True)
    j["train/zeroth_ko"] = lambda s: parquet(
        s, ZEROTH, "data/train-00000-of-00006.parquet", "zeroth_ko", "ko", 7, "zeroth")
    for lang in FLEURS_LANG:
        j[f"train/fleurs_{lang}"] = lambda s, lang=lang: fleurs(s, "train", lang, 7)
    return j


def run(name, job):
    if done(name):
        return
    for attempt in range(4):
        try:
            return job(name.split("/")[0])
        except (OSError, tarfile.TarError, EOFError, ValueError) as e:
            print(f"{name}: attempt {attempt}: {e!r}", flush=True)
            time.sleep(10)


def main():
    todo = {k: v for k, v in jobs().items() if not sys.argv[1:] or any(a in k for a in sys.argv[1:])}
    with ThreadPoolExecutor(4) as pool:
        for f in [pool.submit(run, k, v) for k, v in todo.items()]:
            f.result()


if __name__ == "__main__":
    main()
