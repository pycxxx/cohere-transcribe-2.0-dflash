#!/bin/bash
# On the Mac: get a GPU (an A100, after ROUNDS refusals an L4), wait for the user to mount Drive, train the draft
# with SCRIPT (ablation: from the features kept there; full: collect and label first), fetch the results. Checkpoints go to Drive every 2,500 steps.
# usage: [SCRIPT=full] [ROUNDS=0: only an L4] [ADOPT=1] full_drive.sh OUT_DIR 'RUN_X=...|RUN_Y=...'
set -u
out=$1 vars=$2 s=dflash-full rounds=${ROUNDS:-3} script=${SCRIPT:-ablation} started=
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out"
say() { echo "$(date +%H:%M:%S) $*"; }
colab() { perl -e 'alarm shift; exec @ARGV' "${T:-180}" colab "$@"; }     # a reply can get lost: never wait for ever
py() { colab exec -s $s --timeout "${2:-60}" <<<"$1" 2>&1; }
# Once training runs, losing touch must not end it: the VM releases itself.
release() { [ "$started" ] && { say "left running"; return; }; colab stop -s $s 2>&1 | tail -1; colab sessions 2>&1 | tail -2; }
trap release EXIT; trap 'exit 1' INT TERM
COPYFILE_DISABLE=1 tar czf "$out/code.tgz" -C "$here/.." src -C "$here" "$script.py"
round=1
# ADOPT=1: take over a runtime opened in the browser, whichever of the two GPUs it got.
while [ "${ADOPT:-}" ]; do
  for gpu in A100 L4; do
    ~/.local/share/uv/tools/google-colab-cli/bin/python "$here/adopt.py" $s $gpu 2>&1 | grep -q adopted && { mem=browser; break 2; }
  done
  sleep 5
done
while [ ! "${ADOPT:-}" ]; do
  [ $round -le $rounds ] && gpu=A100 || gpu=L4
  for mem in "" --high-mem; do
    [ $gpu = L4 ] && [ "$mem" ] && continue
    r=$(T=600 colab new -s $s --gpu $gpu $mem 2>&1) && break 2
    say "round $round: no $gpu $mem: $(echo "$r" | tr '\n' ' ' | grep -oE 'HTTP [0-9]+|[A-Z][a-zA-Z]*Error.*' | head -1)"
  done
  [ $round = $rounds ] || sleep 300        # straight on to the L4 after the last A100 round
  round=$((round + 1))
done
say "GOT $gpu $mem"
# Any single request may time out, so each step is tried again, and each may run twice without harm.
again() {       # again WANTED COMMAND...: up to ten tries until the output has WANTED
  local want=$1 i; shift
  for i in 1 2 3 4 5 6 7 8 9 10; do
    r=$("$@" 2>&1); case "$r" in *$want*) echo "$r" | tail -6; return 0;; esac
    say "try $i: $(echo "$r" | tr '\n' ' ' | tail -c 200)"; sleep 10
  done
  return 1
}
T=400 again "PREPARED" colab exec -s $s --timeout 350 -f "$here/full_prep.py" || { say "not prepared"; exit 1; }
again Uploaded colab upload -s $s "$out/code.tgz" /content/code.tgz || exit 1
say "WAITING FOR DRIVE: colab drivemount -s $s"
until T=60 py 'import os; print("MOUNTED" if os.path.isdir("/content/drive/MyDrive") else "not yet")' 30 | grep -q MOUNTED; do
  l=$(colab sessions 2>&1) && echo "$l" | grep -q "No active sessions" && { say "the VM is gone"; exit 1; }; sleep 10
done
say "DRIVE MOUNTED"
[ $gpu = L4 ] && vars="$vars|RUN_LIMIT=14" || vars="$vars|RUN_LIMIT=7"
VARS="$vars" SCRIPT=$script perl -pe 's/ENV/$ENV{VARS}/; s/SCRIPT/$ENV{SCRIPT}/g' "$here/full_start.py" > "$out/start.py"
again STARTED colab exec -s $s --timeout 120 -f "$out/start.py" || exit 1
started=1
miss=0
while :; do
  sleep 60
  r=$(py 'import subprocess; print(subprocess.run("cd /content/work; ls SAVED; tail -n 25 *.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; free -g | sed -n 2p; df -h /content | tail -1", shell=True, capture_output=True, text=True).stdout)')
  case "$r" in *MiB*) miss=0; echo "$r" > "$out/progress.txt";; *) miss=$((miss + 1)); say "no answer: $(echo "$r" | tail -1 | cut -c1-200)";; esac
  [ $miss -ge 60 ] && { say "lost touch with the VM"; exit 1; }
  if [ $miss -ge 5 ] && l=$(colab sessions 2>&1) && echo "$l" | grep -q "No active sessions"; then say "the VM is gone"; exit 1; fi
  case "$r" in SAVED*) break;; esac
done
py 'import subprocess; subprocess.run("cd /content/work && tar cf /content/out.tar $(ls -d *.log result.json hours.json data/overlap.json data/features/nano/dev data/features/nano/test run/log.txt run/args.json run/best runs/*/log.txt runs/*/args.json runs/*/best 2>/dev/null); cd /content && split -b 40m out.tar out.part.", shell=True); print("packed")' | tail -1
for p in $(py 'import glob; print("PARTS", *sorted(glob.glob("/content/out.part.*")))' | sed -n 's/^PARTS//p'); do
  for i in 1 2 3; do colab download -s $s "$p" "$out/$(basename "$p")" 2>&1 | grep -q Downloaded && break; done
done
cat "$out"/out.part.* > "$out/out.tar" && tar tf "$out/out.tar" && say "FETCHED"
py 'open("/content/work/FETCHED", "w")' >/dev/null; started=
cat "$out/progress.txt"; say "DRIVER DONE"
