"""Pack the source and a script into a Colab notebook: notebook.py {smoke,full,ablation} OUT.ipynb [PAYLOAD.tgz]

Without PAYLOAD the notebook carries `src` only, which is what `full` and `ablation` need.
"""
import base64
import io
import json
import sys
import tarfile
from pathlib import Path

here = Path(__file__).parent
kind, out = sys.argv[1], Path(sys.argv[2])
if len(sys.argv) > 3:
    payload = Path(sys.argv[3]).read_bytes()
else:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in sorted((here.parent / "src").rglob("*.py")):
            t.add(f, f.relative_to(here.parent))
    payload = buf.getvalue()
unpack = f'''import base64
PAYLOAD = "{base64.b64encode(payload).decode()}"
open("/content/smoke.tgz", "wb").write(base64.b64decode(PAYLOAD))
SCRIPT = {(here / f"{kind}.py").read_text()!r}
'''
run = '''import traceback
try:
    exec(compile(SCRIPT, "run.py", "exec"), {"__name__": "__main__"})
except BaseException:
    traceback.print_exc()
    print("FAILED: releasing the VM", flush=True)
    from google.colab import runtime
    runtime.unassign()
    raise
'''
# The mount asks for consent; without it the VM must not wait for ever.
mount = '''import subprocess, threading
from google.colab import drive, runtime
late = threading.Timer(900, runtime.unassign)
late.start()
subprocess.run("mkdir -p /content/work && tar xzf /content/smoke.tgz -C /content/work && pip install -q "
               "'transformers[audio]==5.27.1' soxr soundfile safetensors tokenizers pyarrow py3langid",
               shell=True, check=True)
drive.mount("/content/drive")
late.cancel()
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; df -h /content | tail -1",
                     shell=True, capture_output=True, text=True).stdout)
'''
save = 'from google.colab import files\nfiles.download("/content/out.tgz")'
cells = [unpack, run, save] if kind == "smoke" else [unpack, mount, run]
nb = {"nbformat": 4, "nbformat_minor": 0,
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
                for s in cells],
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "name": out.name, "provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
out.write_text(json.dumps(nb))
print(out, round(out.stat().st_size / 1e6, 2), "MB")
