"""Runs on the Colab VM: label, train 100 steps, save, and measure. Started by smoke.sh."""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

LIMIT_MIN = 35


def release():
    from google.colab import runtime

    print("watchdog: releasing the VM", flush=True)
    runtime.unassign()


watchdog = threading.Timer(LIMIT_MIN * 60, release)      # should the Mac lose its connection
watchdog.daemon = True
watchdog.start()


def sh(cmd, **kw):
    t = time.time()
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"exit {p.returncode}: {cmd}")
    print(f"[{time.time() - t:.0f} s]", flush=True)


W = Path("/content/work")
W.mkdir(exist_ok=True)
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; free -g | sed -n 2p; "
   "df -h /content | tail -1; python --version; python -c 'import torch; print(torch.__version__)'")
sh("tar xzf /content/smoke.tgz -C /content/work")
sh("pip install -q 'transformers[audio]==5.27.1' soxr soundfile safetensors tokenizers pyarrow 2>&1 | tail -3")
env = os.environ | {"PYTHONPATH": str(W / "src"), "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
# The smoke clips repeated, about 7 hours, only to time the labelling.
bench = W / "data/audio/bench"
bench.mkdir(exist_ok=True)
blob, rows = b"", []
for f in sorted((W / "data/audio/train").glob("*.jsonl")):
    b = f.with_suffix(".bin").read_bytes()
    rows += [r | {"offset": r["offset"] + len(blob)} for r in map(json.loads, open(f))]
    blob += b
(bench / "tiled.bin").write_bytes(blob)
(bench / "tiled.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows * 15))
for split in ("train", "dev", "bench"):
    sh(f"{sys.executable} -m cohere_dflash.cuda.label 2b {split}", cwd=W, env=env)
train = f"{sys.executable} -m cohere_dflash.cuda.train 2b"
sh(f"{train} runs/smoke --steps 60 --log-every 20 --eval-every 60", cwd=W, env=env)
sh(f"{train} runs/smoke --steps 100 --log-every 20 --eval-every 100", cwd=W, env=env)      # resumes at 60
sh(f"{train} runs/big --steps 60 --log-every 20 --eval-every 60 --frames 20000", cwd=W, env=env)
sh(f"""{sys.executable} -c '
from huggingface_hub import snapshot_download
from cohere_dflash.accept import ratio
from cohere_dflash.cuda.model import Target, load
from cohere_dflash.cuda.train import evaluate
from cohere_dflash.dataset import Features
d = load(snapshot_download("pycxxx/cohere-transcribe-2.0-dflash")).cuda()
t = Target("2b", encoder=False)
for s in ("dev", "train"):
    r = evaluate(t, d, Features("2b", s))
    print("published draft,", s, round(ratio(r), 3), {{k[0]: round(ratio(r, k[0].split("_")[0], k[1]), 2) for k in r}})
'""", cwd=W, env=env)
sh(f"""{sys.executable} -c '
import time
from cohere_dflash.data import HF, open_url
from cohere_dflash.spoken import YODAS
r, t, n = open_url(HF.format(*YODAS, "data/en000/audio/00000001.tar.gz")), time.time(), 0
while time.time() - t < 15 and (b := r.read(1 << 22)): n += len(b)
print("download MB/s", round(n / 1e6 / (time.time() - t)))
'""", cwd=W, env=env)
out = W / "out"
sh(f"""{sys.executable} -c '
from cohere_dflash.cuda.model import load, save
save(load("runs/smoke/best"), "out/best")      # BF16, to halve the download
'""", cwd=W, env=env)
shutil.copy(W / "runs/smoke/log.txt", out)
shutil.copytree(W / "data/features/2b/dev", out / "dev")
sh("tar czf /content/out.tgz -C /content/work out; ls -la /content/out.tgz")
import inspect  # noqa: E402

from google.colab import runtime  # noqa: E402

print(inspect.getsource(runtime.unassign))
print("SMOKE OK", flush=True)
