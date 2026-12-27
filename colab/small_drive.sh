#!/bin/bash
# On the Mac: wait for GPU ($1, or cpu), upload the small sample, run it, fetch the results, release the VM.
# With ADOPT=SECONDS it looks that often for a runtime opened in the browser instead of asking for one.
# usage: small_drive.sh A100|L4|cpu OUT_DIR [ENV=... ...]     (an L4 has 22 GB: RUN_AT_ONCE=1)
set -u
gpu=$1 out=$2 s=dflash-small-$1; shift 2
here=$(cd "$(dirname "$0")" && pwd); parts=${PARTS:-/Volumes/owc/dflash/small/parts}
mkdir -p "$out"; say() { echo "$(date +%H:%M:%S) $*"; }
py() { colab exec -s $s --timeout "${2:-120}" <<<"$1" 2>&1; }
release() { colab stop -s $s 2>&1 | tail -1; colab sessions 2>&1 | tail -3; }
trap release EXIT; trap 'exit 1' INT TERM
tar czf "$out/code.tgz" -C "$here/.." src -C "$here" small.py
mem=--high-mem        # the two machine shapes in turn: either may be free
while :; do
  [ "$mem" ] && mem= || mem=--high-mem
  if [ "${ADOPT:-}" ]; then r=$(~/.local/share/uv/tools/google-colab-cli/bin/python "$here/adopt.py" $s $gpu 2>&1)
  elif [ $gpu = cpu ]; then r=$(colab new -s $s 2>&1); else r=$(colab new -s $s --gpu $gpu $mem 2>&1); fi
  if [ $? = 0 ]; then
    [ $gpu = cpu ] && break
    name=$(py 'import subprocess; print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)')
    case "$name" in *$gpu*) say "GOT $name"; break;; esac
    say "not $gpu: $name"; colab stop -s $s >/dev/null 2>&1
  else say "no $gpu $mem: $(echo "$r" | tr '\n' ' ' | tail -c 700)"; fi
  { [ "$mem" ] || [ "${ADOPT:-}" ]; } && sleep ${ADOPT:-300}
done
r=$(colab exec -s $s --timeout 60 -f "$here/small_guard.py" 2>&1); case "$r" in *GUARDED*) ;; *) say "no guard: $r"; exit 1;; esac
say uploading; t=$SECONDS
colab upload -s $s "$out/code.tgz" /content/code.tgz | tail -1
ls "$parts" | xargs -P 6 -I{} sh -c 'for i in 1 2 3; do colab upload -s '$s' '"$parts"'/{} /content/{} 2>&1 | grep -q Uploaded && exit 0; done; echo "upload failed {}"; exit 255' || exit 1
say "uploaded in $((SECONDS - t)) s"
sed "s/ENV/$*/" "$here/small_start.py" > "$out/start.py"
r=$(colab exec -s $s --timeout 600 -f "$out/start.py" 2>&1); echo "$r" | tail -5
case "$r" in *STARTED*) ;; *) exit 1;; esac
miss=0
while :; do
  sleep 45
  r=$(py 'import subprocess; print(subprocess.run("cd /content/work; cat main.log; echo; tail -qn 1 runs/*/log.txt; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout)')
  case "$r" in *:*) miss=0; echo "$r" > "$out/progress.txt";; *) miss=$((miss + 1)); say "no answer: $r";; esac
  [ $miss -ge 8 ] && { say "lost the VM"; exit 1; }
  case "$r" in *"ALL DONE"*) break;; esac
done
py 'import subprocess; subprocess.run("cd /content/work; tar czf /content/out.tgz *.log *.json runs/*/log.txt runs/*/args.json", shell=True); print("packed")' | tail -1
colab download -s $s /content/out.tgz "$out/out.tgz" | tail -1
cat "$out/progress.txt"; say "DRIVER DONE"
