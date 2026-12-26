"""Pack a payload and smoke.py into one Colab notebook: notebook.py PAYLOAD.tgz OUT.ipynb"""
import base64
import json
import sys
from pathlib import Path

payload, out = Path(sys.argv[1]), Path(sys.argv[2])
script = (Path(__file__).parent / "smoke.py").read_text()
b64 = base64.b64encode(payload.read_bytes()).decode()
run = f'''import base64, traceback
open("/content/smoke.tgz", "wb").write(base64.b64decode(PAYLOAD))
SCRIPT = {script!r}
try:
    exec(compile(SCRIPT, "smoke.py", "exec"), {{"__name__": "__main__"}})
except BaseException:
    traceback.print_exc()
    print("SMOKE FAILED: releasing the VM", flush=True)
    from google.colab import runtime
    runtime.unassign()
    raise
'''
save = 'from google.colab import files\nfiles.download("/content/out.tgz")'


def cell(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


nb = {"nbformat": 4, "nbformat_minor": 0, "cells": [cell(f'PAYLOAD = "{b64}"'), cell(run), cell(save)],
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "name": out.name, "provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
out.write_text(json.dumps(nb))
print(out, round(out.stat().st_size / 1e6, 1), "MB")
