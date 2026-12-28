# Executed first in the VM's kernel: releases the VM if training has not begun in 40 minutes, and installs.
import subprocess
import threading
import time
from pathlib import Path


def guard():
    time.sleep(2400)
    if not list(Path("/content/work").glob("*.log")):
        from google.colab import runtime
        runtime.unassign()


if "guarding" not in globals():
    guarding = threading.Thread(target=guard, daemon=True)
    guarding.start()
print("GUARDED")
subprocess.run("pip install -q 'transformers[audio]==5.27.1' soxr soundfile safetensors tokenizers pyarrow py3langid",
               shell=True, check=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; "
                     "df -h /content | tail -1", shell=True, capture_output=True, text=True).stdout)
print("PREPARED")
