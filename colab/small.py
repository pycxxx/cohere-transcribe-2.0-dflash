"""Runs on the VM, detached: trains each design on the small sample, a few at a time, then tests them."""
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path(__file__).parent
STEPS, AT_ONCE = os.environ.get("RUN_STEPS", "2500"), int(os.environ.get("RUN_AT_ONCE", "3"))
FIVE = ["--layers", "3,4,5,6,7", "--context", "1,2,3,4,5", "--rank", "256"]
RUNS = {
    "dflash2+enc": FIVE + ["--dflash", "2"],
    "D": ["--layers", "3,7", "--conv", "--rank", "256"],
    "dflash+enc": FIVE + ["--dflash", "1"],
    "A": ["--layers", "3,7"],
    "dflash2+enc-2layers": FIVE + ["--dflash", "2", "--layers", "3,7"],
    "dflash2": FIVE + ["--dflash", "2", "--no-cross"],
    "dflash": FIVE + ["--dflash", "1", "--no-cross"],
}
wanted = os.environ.get("RUN_ONLY", "").split()
RUNS = {k: v for k, v in RUNS.items() if not wanted or k in wanted}
env = os.environ | {"PYTHONPATH": str(WORK / "src"), "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONWARNINGS": "ignore",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def call(name, *args):
    with open(WORK / f"{name}.log", "a") as f:
        return subprocess.run([sys.executable, "-m", *args], cwd=WORK, env=env, stdout=f, stderr=f).returncode


def train(name):
    say("start", name)
    every = str(max(1, int(STEPS) // 5))
    args = ["cohere_dflash.cuda.train", "2b", f"runs/{name}", "--steps", STEPS, "--eval-every", every,
            "--log-every", str(max(1, int(STEPS) // 25)), *RUNS[name]]
    for _ in range(2):      # a second try resumes, should memory have run out beside the others
        if not call(name, *args):
            say("trained", name, (WORK / "runs" / name / "log.txt").read_text().splitlines()[-1])
            return name
    say("FAILED", name, (WORK / f"{name}.log").read_text()[-1500:])


def test(split):
    code = call(f"test-{split}", "cohere_dflash.cuda.evaluate", "2b", split, f"{split}.json",
                *(f"runs/{n}/best" for n in done))
    say("tested" if not code else "FAILED", split)


try:
    subprocess.run([sys.executable, "-c", "from cohere_dflash.cuda.model import Target; Target('2b', encoder=False)"],
                   cwd=WORK, env=env, check=True)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        done = [n for n in pool.map(train, RUNS) if n]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(test, ("test", "spon")))
    say("trained and tested", json.dumps(done))
except BaseException:
    say("FAILED", traceback.format_exc())
(WORK / "DONE").write_text("")
say("ALL DONE")
