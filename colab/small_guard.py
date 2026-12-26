# Executed first in the VM's kernel: releases the VM when the work is over, stuck, never started or too late.
import threading
import time
from pathlib import Path


def guard():
    from google.colab import runtime
    work, began = Path("/content/work"), time.time()
    while True:
        time.sleep(30)
        now, logs, done = time.time(), [f.stat().st_mtime for f in work.glob("*.log")], work / "DONE"
        stuck = now - max(logs) > 900 if logs else now - began > 2400
        if stuck or now - began > 2.5 * 3600 or (done.exists() and now - done.stat().st_mtime > 600):
            runtime.unassign()


threading.Thread(target=guard, daemon=True).start()
print("GUARDED")
