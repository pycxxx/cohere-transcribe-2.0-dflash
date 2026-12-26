#!/bin/bash
# The smoke test on a Colab GPU: colab/smoke.sh WORKDIR [GPU ...]. GPUs are tried in order; name one again to
# retry it, 2 minutes later. The VM is released however this ends.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd) work=$1 name=dflash-smoke
shift; [ $# -gt 0 ] || set -- A100
stop() { colab stop -s $name </dev/null || true; colab sessions </dev/null; colab usage </dev/null; }
trap stop EXIT
trap 'exit 130' INT TERM HUP
rm -rf "$work/stage" && mkdir -p "$work/stage/data/audio"
cp -R "$repo/src" "$work/stage/"
cp -R "$work/data/audio/train" "$work/stage/data/audio/"
cp -R "$repo/data/audio/dev" "$work/stage/data/audio/"
COPYFILE_DISABLE=1 tar czf "$work/smoke.tgz" --exclude __pycache__ -C "$work/stage" .
colab usage </dev/null
got=
for gpu; do
  if colab new -s $name --gpu "$gpu" </dev/null; then got=$gpu; break; fi
  colab sessions </dev/null | grep -q 'No active sessions' || { echo "a VM may be left: see colab sessions"; exit 1; }
  sleep 120
done
[ -n "$got" ] || { echo "no GPU to be had"; exit 1; }
colab upload -s $name "$work/smoke.tgz" /content/smoke.tgz </dev/null
colab exec -s $name -f "$repo/colab/smoke.py" --timeout 600 </dev/null
colab usage </dev/null
colab download -s $name /content/out.tgz "$work/out.tgz" </dev/null
