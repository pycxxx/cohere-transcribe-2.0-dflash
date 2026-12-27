# Executed in the VM's kernel after the upload: unpack and start small.py detached.
import subprocess

subprocess.run("""set -o pipefail; (which zstd || apt-get install -qq zstd) &&
mkdir -p /content/work && cd /content/work && cat /content/part.* | zstd -d | tar xf - &&
tar xzf /content/code.tgz && rm /content/part.* &&
find . -name '._*' -delete &&      # macOS's tar adds these, and they look like data files
pip install -q 'transformers[audio]==5.27.1' safetensors tokenizers""", shell=True, check=True, executable="/bin/bash")
subprocess.Popen("ENV nohup python small.py > main.log 2>&1", shell=True, cwd="/content/work", start_new_session=True)
print("STARTED")
