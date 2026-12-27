"""Drafts of different designs on the data `full.py` left on Google Drive. Packed into a notebook by notebook.py.

All variants train at once on one GPU. Runs are kept in KEEP/ablation, apart from the published draft's, and a new
VM goes on from there. The VM releases itself at the end, on an error, when nothing has happened for STALL minutes,
and after LIMIT hours.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

E = os.environ.get
TARGET, STEPS = "2b", int(E("RUN_STEPS", "20000"))
WORK, KEEP = Path(E("RUN_WORK", "/content/work")), Path(E("RUN_KEEP", "/content/drive/MyDrive/dflash-2b-spoken"))
OPTIONS = {
    "A": [],                                                            # the published design
    "B": ["--conv"],
    "C": ["--rank", "256"],
    "D": ["--conv", "--rank", "256"],
    "E": ["--conv", "--rank", "256", "--context", "1,2,3,4,5,6"],       # a context pass, as in DFlash 2
    "F": ["--dflash", "2", "--rank", "256", "--context", "1,2,3,4,5"],  # DFlash 2 and the cross-attention
}
RUNS = E("RUN_VARIANTS", "A-0 D-0 E-0").split()                         # variant-seed
STALL, LIMIT = 25, float(E("RUN_LIMIT", "2"))       # hours; 5 on an L4, which costs under a third of an A100
OUT = KEEP / E("RUN_OUT", "ablation")
OLD = E("RUN_OLD", "").split()             # published drafts to test beside the runs
SHARE = float(E("RUN_SHARE", "0.6"))       # of the training packs; 20,000 steps read about 320,000 clips
COLAB = "google.colab" in sys.modules or Path("/content").exists()
env = os.environ | {"PYTHONPATH": str(WORK / "src"), "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONWARNINGS": "ignore",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
began = moved = time.time()
running, kept, lock, failed = [], set(), threading.Lock(), []


def say(*x, progress=True):
    global moved
    if progress:
        moved = time.time()
    line = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
    with lock:
        print(line, flush=True)
        with open(WORK / "ablation.log", "a") as f:
            f.write(line + "\n")


def release():
    if COLAB:
        from google.colab import runtime

        runtime.unassign()


def copy(src, dst):
    """In plain reads: one large request, as `copyfile` makes, has Drive's client hold the whole file in memory."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as a, open(tmp, "wb") as b:
        shutil.copyfileobj(a, b, 8 << 20)
    tmp.replace(dst)


def keep_log():
    try:
        copy(WORK / "ablation.log", OUT / f"logs/{int(began)}.log")
    except OSError as e:
        print("log not kept:", e, flush=True)


def watchdog():
    while True:
        time.sleep(30)
        idle, up = (time.time() - moved) / 60, (time.time() - began) / 3600
        if idle > STALL or up > LIMIT:
            print(f"watchdog: idle {idle:.0f} min, up {up:.1f} h: releasing the VM", flush=True)
            keep_log()
            release()


def start(name, *args):
    p = subprocess.Popen([sys.executable, "-m", *map(str, args)], cwd=WORK, env=env, text=True, errors="replace",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    running.append(p)
    p.name = name

    def read():
        for line in p.stdout:
            if line.strip() and "Warning: You are sending" not in line:
                say(f"[{name}]", line.rstrip()[:400])

    p.reader = threading.Thread(target=read, daemon=True)
    p.reader.start()
    return p


def finish(p):
    code = p.wait()
    p.reader.join(30)
    if code:
        raise RuntimeError(f"{p.name}: exit {code}")


def memory(field):
    if not Path("/proc/meminfo").exists():
        return 32e9
    return int(re.search(field + r":\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024


def restore():
    root = Path("data/features") / TARGET
    files = [f for f in (KEEP / root).glob("*/*") if f.suffix in (".feat", ".scale", ".jsonl")]
    if not files:
        raise RuntimeError(f"no features in {KEEP / root}")
    # Batches are read at random from memory-mapped files. Up to RUN_SHARE of every language is taken; without
    # RUN_FROM_DISK, no more than fits in memory.
    packs = {}
    for f in files:
        if f.suffix == ".feat" and f.parent.name == "train":
            packs.setdefault(f.stem.rsplit("_", 1)[1], []).append(f)
    disk = shutil.disk_usage(WORK).free
    room = disk - 40e9 if E("RUN_FROM_DISK") else memory("MemTotal") * 0.7
    full = sum(f.stat().st_size for v in packs.values() for f in v)
    share, chosen = min(1.0, SHARE, room / full), set()
    for v in packs.values():
        v.sort(key=lambda f: hashlib.md5(f.stem.encode()).hexdigest())
        chosen.update(f.stem for f in v[: max(1, round(len(v) * share))])
    files = [f for f in files if f.parent.name != "train" or f.stem in chosen]
    say(f"training on {len(chosen)} of {sum(map(len, packs.values()))} packs; {memory('MemTotal') / 1e9:.0f} GB memory, "
        f"{disk / 1e9:.0f} GB of disk free")
    todo = [(f, WORK / f.relative_to(KEEP)) for f in files]
    todo += [(f, WORK / "runs" / f.relative_to(OUT / "runs")) for f in (OUT / "runs").glob("*/*/*") if f.suffix != ".tmp"]
    todo.append((KEEP / "overlap.json", WORK / "data/overlap.json"))
    todo = [(a, b) for a, b in todo if not b.exists() or b.stat().st_size != a.stat().st_size]
    size, done, t = sum(a.stat().st_size for a, _ in todo), 0, time.time()
    say(f"restoring {len(todo)} files, {size / 1e9:.1f} GB")
    with ThreadPoolExecutor(3) as pool:
        for i, n in enumerate(pool.map(lambda x: copy(*x) or x[1].stat().st_size, todo)):
            done += n
            if i % 20 == 19:
                say(f"restored {done / 1e9:.1f} GB, {done / 1e6 / (time.time() - t):.0f} MB/s, "
                    f"{memory('MemAvailable') / 1e9:.0f} GB of memory free")
    say(f"restored in {time.time() - t:.0f} s")


def keep_runs():
    for f in (WORK / "runs").glob("*/*/*"):
        if f.suffix == ".tmp" or f.parent.suffix == ".tmp" or time.time() - f.stat().st_mtime < 5:
            continue
        stamp = (str(f), f.stat().st_mtime_ns)
        if stamp not in kept:
            copy(f, OUT / f.relative_to(WORK))
            kept.add(stamp)
    keep_log()


def main():
    global LIMIT
    OUT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=watchdog, daemon=True).start()
    if COLAB:
        gpu = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip()
        if "L4" in gpu and "RUN_LIMIT" not in os.environ:
            LIMIT = 5.0
        say(gpu, f"up to {LIMIT:.0f} h")
    restore()
    train = []
    for run in RUNS:
        variant, seed = run.split("-")
        train.append(start(run, "cohere_dflash.cuda.train", TARGET, f"runs/{run}", "--layers", "3,7", "--steps", STEPS,
                           "--seed", seed, "--log-every", min(500, STEPS // 2), "--eval-every", min(2500, STEPS // 2),
                           *OPTIONS[variant]))
    last = time.time()
    while any(p.poll() is None for p in train):
        if any(p.poll() for p in train):
            break
        time.sleep(5)
        if time.time() - last > 300:
            last = time.time()
            keep_runs()
            say(f"{memory('MemAvailable') / 1e9:.0f} GB of memory and {shutil.disk_usage(WORK).free / 1e9:.0f} GB of "
                "disk free", progress=False)
    for p in train:
        if p.poll() != 0 and any(q.poll() for q in train):
            [q.terminate() for q in train if q.poll() is None]
        finish(p)
    time.sleep(6)
    keep_runs()
    finish(start("eval", "cohere_dflash.cuda.evaluate", TARGET, "test", "result.json", *OLD,
                 *(f"runs/{r}/best" for r in RUNS)))
    copy(WORK / "result.json", OUT / "result.json")
    say("RESULT", json.dumps({r: open(WORK / f"runs/{r}/log.txt").read().strip().splitlines()[-1] for r in RUNS}))
    say("ALL DONE")


try:
    main()
except BaseException:
    say("FAILED", traceback.format_exc())
    failed.append(1)
finally:
    for p in running:
        if p.poll() is None:
            p.terminate()
    keep_log()
    if COLAB:
        try:
            from google.colab import drive

            drive.flush_and_unmount()
            (WORK / "SAVED").touch()
            until = time.time() + 60 * float(E("RUN_HOLD", "0"))       # for the results to be fetched
            while time.time() < until and not (WORK / "FETCHED").exists():
                time.sleep(5)
        finally:
            release()
    if failed:
        sys.exit(1)
