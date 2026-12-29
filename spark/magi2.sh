#!/usr/bin/env bash
# MAGI-2 video (with sound) on four Sparks. Run on the head Spark:
#   magi2.sh gen "prompt" [--seconds 5] [--res 540p|720p] [--fps 12.5|25] [--ar 16:9] [--seed 42] [--image first.jpg] [--name clip1]
#   magi2.sh batch samples.json      several videos with one model load (fields as in the release's --samples)
#   magi2.sh stop | status
# Anything else that holds memory on the Sparks must be stopped first: MAGI-2 needs nearly all of it.
# Each run loads the text encoder, frees it, then loads the video model on all four Sparks (a few minutes).
# Videos land in ~/magi2/output on this Spark. Non-commercial licence (MAGI Model Community License).
B=$HOME/magi2; NEED=${MAGI2_NEED_GB:-100}
[ -f "$B/cluster.conf" ] && . "$B/cluster.conf"   # WORKERS="user@addr user@addr user@addr" (see spark/cluster.conf.example)
W=${WORKERS:?set WORKERS in ~/magi2/cluster.conf: the ssh targets of the three other Sparks}
each() { "$B/node.sh" "$@"; for h in $W; do ssh $h "~/magi2/node.sh $*" </dev/null; done; }
# Stops the run if any Spark is nearly out of memory (unified memory: running out freezes the whole machine).
guard() { while sleep 5; do for h in "" $W; do
  m=$( { [ -z "$h" ] && cat /proc/meminfo || ssh $h cat /proc/meminfo </dev/null; } | awk '/MemAvailable/{print int($2/1048576)}')
  if [ "${m:-99}" -lt "${MAGI2_MIN_FREE_GB:-3}" ]; then echo "[magi2] stopped: ${h:-the head Spark} is down to $m GB of free memory (use a smaller clip, or MAGI2_MODEL=transformer-nvfp4)"; each stop >/dev/null 2>&1; return; fi
done; done; }
run() {   # $1 = samples file
  for h in "" $W; do
    f=$( { [ -z "$h" ] && free -g || ssh $h free -g </dev/null; } | awk '/Mem:/{print $7}')
    [ "${f:-0}" -lt "$NEED" ] && { echo "${h:-the head Spark} has only ${f} GB of memory free, MAGI-2 needs about $NEED on each Spark: stop what is running first"; exit 1; }
  done
  [ -n "$("$B/node.sh" status | grep running)" ] && { echo "MAGI-2 is already running (magi2.sh stop)"; exit 1; }
  S=$B/run/samples.json; [ "$1" != "$S" ] && cp "$1" "$S"
  for h in $W; do scp -q "$S" $h:magi2/run/samples.json </dev/null || exit 1; done
  T0=$(date +%s)
  if [ "${MAGI2_REUSE:-0}" = 1 ] && python3 -c 'import json,os,sys; sys.exit(0 if all(os.path.isfile(os.path.expanduser("~/magi2/output/.cond/%s.pt" % x.get("name", "sample_%03d" % i))) for i, x in enumerate(json.load(open(sys.argv[1])))) else 1)' "$S"; then
    echo "== 1/2 prompt already read (MAGI2_REUSE=1)"
  else
    echo "== 1/2 reading the prompt (text encoder)"; "$B/node.sh" encode --samples "$S" --output "$B/output" 2>&1 | tee "$B/logs/encode.log" | grep --line-buffered -E "^\[magi2\]|Error|error|Traceback|Killed"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "the text encoder failed: see $B/logs/encode.log"; exit 1; }
  fi
  echo "== 2/2 video model on the four Sparks"
  ENVS=; for v in MAGI2_ATTN MAGI2_PROFILE MAGI2_MOE MAGI2_MOE_ROWS MAGI2_FUSED MAGI2_TE_DIRECT MAGI2_TE_THREADS MAGI2_MODEL; do [ -n "${!v}" ] && ENVS="$ENVS $v=${!v}"; done
  setsid -f "$B/node.sh" wserver > "$B/logs/wserver.log" 2>&1 < /dev/null; sleep 1
  r=1; for h in $W; do ssh $h "$ENVS setsid -f ~/magi2/node.sh rank $r --samples ~/magi2/run/samples.json --output ~/magi2/output > ~/magi2/logs/rank.log 2>&1 < /dev/null" </dev/null || exit 1; r=$((r+1)); done
  guard & G=$!
  "$B/node.sh" rank 0 --samples "$S" --output "$B/output" 2>&1 | tee "$B/logs/rank.log" | grep --line-buffered -E "^\[magi2\]|Error|error|Traceback|Killed"
  rc=${PIPESTATUS[0]}
  kill $G 2>/dev/null
  each stop >/dev/null 2>&1
  [ "$rc" = 0 ] && echo "done in $(( $(date +%s) - T0 )) s: $(ls -t "$B"/output/*.mp4 2>/dev/null | head -1)" || { echo "failed (exit $rc): see $B/logs/rank.log here and ~/magi2/logs/rank.log on the other Sparks"; exit 1; }
}
case "$1" in
  gen)
    shift; P=${1:?prompt}; shift
    SEC=5; RES=540p; FPS=12.5; AR=16:9; SEED=42; IMG=; NAME=magi2-$(date +%Y%m%d-%H%M%S)
    while [ $# -gt 0 ]; do case "$1" in
      --seconds) SEC=$2;; --res) RES=$2;; --fps) FPS=$2;; --ar) AR=$2;; --seed) SEED=$2;; --image) IMG=$(realpath "$2");; --name) NAME=$2;;
      *) echo "unknown option $1"; exit 1;; esac; shift 2; done
    P="$P" SEC=$SEC RES=$RES FPS=$FPS AR=$AR SEED=$SEED IMG="$IMG" NAME="$NAME" python3 -c '
import json, os
e = os.environ
s = {"prompt": e["P"], "seconds": float(e["SEC"]), "resolution": e["RES"], "fps": float(e["FPS"]), "aspect_ratio": e["AR"], "seed": int(e["SEED"]), "name": e["NAME"]}
if e["IMG"]: s["image"] = e["IMG"]
json.dump([s], open(os.path.expanduser("~/magi2/run/samples.json"), "w"), ensure_ascii=False, indent=1)'
    run "$B/run/samples.json" ;;
  batch) run "$(realpath "${2:?samples file}")" ;;
  stop) each stop ;;
  status) each status ;;
  *) sed -n 2,9p "$0" ;;
esac
