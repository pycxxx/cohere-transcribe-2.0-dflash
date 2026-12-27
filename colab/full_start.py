# Executed in the VM's kernel once Drive is mounted: runs ablation.py in a thread, as only the kernel can release the VM.
import os
import subprocess
import threading
from pathlib import Path

if "training" not in globals():       # the request may come twice
    subprocess.run("mkdir -p /content/work && tar xzf /content/code.tgz -C /content/work && "
                   "find /content/work -name '._*' -delete", shell=True, check=True)
    os.environ |= dict(x.split("=", 1) for x in """ENV""".split("|") if x)
    code = compile(Path("/content/work/ablation.py").read_text(), "ablation.py", "exec")
    training = threading.Thread(target=exec, args=(code, {"__name__": "__main__"}), daemon=True)
    training.start()
print("STARTED")
