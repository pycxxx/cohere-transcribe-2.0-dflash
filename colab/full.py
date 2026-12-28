"""The whole training run on a Colab VM: collect, label, train, evaluate. Packed into a notebook by notebook.py,
or started from the Mac by full_drive.sh.

Everything finished is copied to KEEP (Google Drive), and a new VM goes on from there. The VM releases itself at
the end, on an error, when nothing has happened for STALL minutes, and after LIMIT hours.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

E = os.environ.get
TARGET, STEPS = E("RUN_TARGET", "2b"), int(E("RUN_STEPS", "100000"))
WORK, KEEP = Path(E("RUN_WORK", "/content/work")), Path(E("RUN_KEEP", f"/content/drive/MyDrive/dflash-{TARGET}-spoken"))
SMALL = E("RUN_SMALL", "").split()           # these spoken packs only, to try the script out
SMALL_ARGS = E("RUN_SMALL_ARGS", "").split()
OLD_DRAFT = E("RUN_OLD", f"pycxxx/cohere-transcribe-2.0-{'' if TARGET == '2b' else TARGET + '-'}dflash")
LAYERS, CONTEXT = {"2b": ("3,7", "1,2,3,4,5"), "nano": ("1,3", "0,1,2,3")}[TARGET]
STALL, LIMIT = 45, float(E("RUN_LIMIT", "14"))      # minutes, hours
COLAB = "google.colab" in sys.modules or Path("/content").exists()
PY = sys.executable
env = os.environ | {"PYTHONPATH": str(WORK / "src"), "HF_HUB_DISABLE_PROGRESS_BARS": "1", "DFLASH_CODEC": "FLAC",
                    "PYTHONWARNINGS": "ignore", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
began = moved = time.time()
running, failed = [], []


def say(*x):
    global moved
    moved = time.time()
    line = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
    print(line, flush=True)
    with open(WORK / "full.log", "a") as f:
        f.write(line + "\n")


def release():
    if COLAB:
        from google.colab import runtime

        runtime.unassign()


def watchdog():
    while True:
        time.sleep(30)
        idle, up = (time.time() - moved) / 60, (time.time() - began) / 3600
        if idle > STALL or up > LIMIT:
            print(f"watchdog: idle {idle:.0f} min, up {up:.1f} h: releasing the VM", flush=True)
            keep_logs()
            release()


def start(name, *args):
    p = subprocess.Popen([PY, "-m", *map(str, args)], cwd=WORK, env=env, text=True, errors="replace",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    running.append(p)

    def read():
        for line in p.stdout:
            if line.strip() and "Warning: You are sending" not in line:
                say(f"[{name}]", line.rstrip()[:400])

    p.reader = threading.Thread(target=read, daemon=True)
    p.reader.start()
    p.name = name
    return p


def finish(p):
    code = p.wait()
    p.reader.join(30)
    if code:
        raise RuntimeError(f"{p.name}: exit {code}")


def copy(src, dst):
    """In plain reads: one large request, as `copyfile` makes, has Drive's client hold the whole file in memory."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as a, open(tmp, "wb") as b:
        shutil.copyfileobj(a, b, 8 << 20)
    tmp.replace(dst)


def keep_logs():
    try:
        copy(WORK / "full.log", KEEP / f"logs/full-{int(began)}.log")
    except OSError as e:
        print("log not kept:", e, flush=True)


FEATURES = Path("data/features") / TARGET
kept = set()


def keep_features():
    """Copy finished packs; the .jsonl goes last, as it marks a pack as complete."""
    for f in sorted((WORK / FEATURES).glob("*/*.jsonl")):
        rel = f.relative_to(WORK)
        if rel not in kept:
            for s in (".feat", ".scale", ".jsonl"):
                copy(f.with_suffix(s), (KEEP / rel).with_suffix(s))
            kept.add(rel)


def restore():
    found = sorted((KEEP / FEATURES).glob("*/*.jsonl"))
    for i, f in enumerate(found):
        rel = f.relative_to(KEEP)
        for s in (".feat", ".scale", ".jsonl"):
            copy(f.with_suffix(s), (WORK / rel).with_suffix(s))
        kept.add(rel)
        if i % 10 == 9:
            say(f"restored {i + 1}/{len(found)} packs")
    for run in ("last", "best"):
        for f in (KEEP / "run" / run).glob("*"):
            if f.suffix != ".tmp":
                copy(f, WORK / "run" / run / f.name)
    if (KEEP / "run/log.txt").exists():
        copy(KEEP / "run/log.txt", WORK / "run/log.txt")
    say(f"restored {len(found)} packs from {KEEP}")


def keep_run():
    """`last` goes to a new directory name first, so a cut-off copy never replaces a good one."""
    for run in ("best", "last"):
        src, dst = WORK / "run" / run, KEEP / "run" / run
        if src.exists():
            for f in src.glob("*"):
                stamp = (run, f.name, f.stat().st_mtime_ns)
                if stamp not in kept:
                    copy(f, dst / f.name)
                    kept.add(stamp)
    if (WORK / "run/log.txt").exists():
        copy(WORK / "run/log.txt", KEEP / "run/log.txt")
    keep_logs()


def hours_by_source():
    h = {}
    for f in (WORK / FEATURES).glob("*/*.jsonl"):
        split = h.setdefault(f.parent.name, {})
        for r in map(json.loads, open(f)):
            k = f"{r['source']}/{r['lang']}"
            split[k] = split.get(k, 0) + r["seconds"] / 3600
    return h


def hours():
    h = {}
    for f in (WORK / FEATURES / "train").glob("*.jsonl"):
        for r in map(json.loads, open(f)):
            h[r["lang"]] = h.get(r["lang"], 0) + r["seconds"] / 3600
    return h


def collect_and_label():
    if (KEEP / "collected").exists():
        return say("collected and labelled before")
    memory = int(subprocess.run("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True,
                                capture_output=True, text=True).stdout.split()[0]) if COLAB else 16000
    workers = max(1, min(3, memory // (19000 if TARGET == "2b" else 10000))) if not SMALL else 2
    sources = [start("spoken", "cohere_dflash.spoken", *SMALL_ARGS, *SMALL)]
    if not SMALL:
        sources.append(start("read", "cohere_dflash.data"))
    label = [start(f"label{i}", "cohere_dflash.cuda.label", TARGET, "--watch", "--share", 0.9 / workers)
             for i in range(workers)]
    flag, last = WORK / "data/collected", 0
    while any(p.poll() is None for p in label):
        if not flag.exists() and all(p.poll() is not None for p in sources):
            for p in sources:
                finish(p)
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.touch()
            say("all audio collected")
        if any(p.poll() for p in sources + label):
            break
        keep_features()
        if time.time() - last > 600:
            last, h = time.time(), hours()
            waiting = len(list((WORK / "data/audio").glob("*/*.bin")))
            say(f"labelled {sum(h.values()):.0f} h in {len(kept)} packs, {waiting} packs of audio waiting,",
                f"{shutil.disk_usage(WORK).free / 1e9:.0f} GB of disk free,", {k: round(v) for k, v in sorted(h.items())})
            keep_logs()
        time.sleep(5)
    for p in label + sources:
        finish(p)
    keep_features()
    (KEEP / "collected").touch()


def train():
    p = start("train", "cohere_dflash.cuda.train", TARGET, "run", "--layers", LAYERS, "--context", CONTEXT, "--dflash", 2,
              "--rank", 256, "--steps", STEPS, "--log-every", min(500, STEPS // 2), "--eval-every", min(2500, STEPS // 2))
    size = 0
    while p.poll() is None:
        time.sleep(5)
        f = WORK / "run/last/state.pt"
        if f.exists() and f.stat().st_mtime_ns != size and time.time() - f.stat().st_mtime > 3:
            size = f.stat().st_mtime_ns
            keep_run()
    finish(p)
    keep_run()


def main():
    KEEP.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(KEEP)
    say(f"{KEEP}: {disk.free / 1e9:.0f} GB free")
    if disk.free < 90e9 and not SMALL:
        raise RuntimeError("Google Drive needs 90 GB free")
    threading.Thread(target=watchdog, daemon=True).start()
    restore()
    shutil.rmtree(WORK / "data/claims", ignore_errors=True)      # of a run that was stopped on this VM
    collect_and_label()
    h = hours()
    say(f"training on {sum(h.values()):.0f} h:", {k: round(v) for k, v in sorted(h.items())})
    (WORK / "outputs/eval").mkdir(parents=True, exist_ok=True)
    finish(start("overlap", "cohere_dflash.overlap", TARGET))
    train()
    finish(start("eval", "cohere_dflash.cuda.evaluate", TARGET, "test", "result.json", OLD_DRAFT, "run/best"))
    copy(WORK / "result.json", KEEP / "result.json")
    copy(WORK / "data/overlap.json", KEEP / "overlap.json")
    (WORK / "hours.json").write_text(json.dumps(hours_by_source()))
    copy(WORK / "hours.json", KEEP / "hours.json")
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
    keep_logs()
    if COLAB:
        try:
            from google.colab import drive

            drive.flush_and_unmount()
            (WORK / "SAVED").touch()
            until = time.time() + 60 * float(E("RUN_HOLD", "0"))       # for the results to be fetched
            while time.time() < until and not (WORK / "FETCHED").exists():
                moved = time.time()
                time.sleep(5)
        finally:
            release()
    if failed:
        sys.exit(1)
