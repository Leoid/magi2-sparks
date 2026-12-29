#!/usr/bin/env bash
# MAGI-2 on this Spark (one of four). Called by the head Spark's ~/magi2.sh:
#   node.sh encode <entry args>     one process: prompt (and image) -> conditions file   (head only)
#   node.sh rank <0-3> <entry args> this Spark's quarter of the video model; rank 0 also decodes and saves
#   node.sh wserver                 serve the weight files to the other Sparks            (head only)
#   node.sh stop | status
B=$HOME/magi2; mkdir -p "$B/logs" "$B/run" "$B/output"
[ -f "$B/cluster.conf" ] && . "$B/cluster.conf"   # HEAD, IF, HCA, RANGE (see spark/cluster.conf.example)
IF=${MAGI2_IF:-${IF:-enP2p1s0f0np0}}; HEAD=${MAGI2_HEAD:-${HEAD:-10.0.0.1}}; PORT=29640; WPORT=29700
export NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA=${MAGI2_HCA:-${HCA:-roceP2p1s0f0}} NCCL_IB_ADDR_FAMILY=AF_INET NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_RANGE=${RANGE:-10.0.0.0/24}
export NCCL_SOCKET_IFNAME=$IF GLOO_SOCKET_IFNAME=$IF NCCL_CROSS_NIC=0 NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0 NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export MAGI2_CKPT_ROOT=${MAGI2_CKPT_ROOT:-$HOME/models/magi2} PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for v in MAGI2_ATTN MAGI2_PROFILE MAGI2_MOE MAGI2_MOE_ROWS MAGI2_FUSED MAGI2_TE_DIRECT MAGI2_TE_THREADS; do [ -n "${!v}" ] && export $v; done
# Which copy of the video model: transformer-hybrid (full-precision attention/routing + 4-bit experts) or transformer-nvfp4 (all 4-bit).
MODEL=${MAGI2_MODEL:-transformer-hybrid}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
PY="$B/venv/bin/python -s"; ENTRY="-m inference.pipeline.entry --config configs/magi2-spark.json --no-enhance"
pids() { pgrep -u "$USER" -f "$B/venv/bin/python -s (-m inference.pipeline.entry|tools/wserver.py|tools/smoke.py)"; }
cd "$B/code" || exit 1
case "$1" in
  encode) shift
    exec $PY $ENTRY --stage encode "$@" ;;
  rank)
    R=${2:?rank}; shift 2
    export RANK=$R WORLD_SIZE=4 LOCAL_RANK=0 MASTER_ADDR=$HEAD MASTER_PORT=$PORT
    if [ "$R" != 0 ]; then export MAGI2_WEIGHTS=tcp://$HEAD:$WPORT; else export MAGI2_WEIGHTS=$MAGI2_CKPT_ROOT/$MODEL; fi
    exec $PY $ENTRY --stage generate "$@" ;;
  smoke) R=${2:?rank}; shift 2; export RANK=$R WORLD_SIZE=4 LOCAL_RANK=0 MASTER_ADDR=$HEAD MASTER_PORT=$PORT; PYTHONPATH=$B/code exec $PY tools/smoke.py "$@" ;;
  wserver) exec $PY tools/wserver.py "$MAGI2_CKPT_ROOT/$MODEL" "$HEAD" "$WPORT" ;;
  stop) p=$(pids); if [ -n "$p" ]; then kill $p; for i in $(seq 1 20); do [ -z "$(pids)" ] && break; sleep 0.5; done; p=$(pids); [ -n "$p" ] && kill -9 $p; echo "$(hostname): stopped"; else echo "$(hostname): not running"; fi ;;
  status) if [ -n "$(pids)" ]; then echo "$(hostname): running, $(free -g | awk '/Mem:/{print $7}') GB memory free"; else echo "$(hostname): stopped, $(free -g | awk '/Mem:/{print $7}') GB memory free"; fi ;;
  *) echo "node.sh encode ... | rank <r> ... | wserver | stop | status" ;;
esac
