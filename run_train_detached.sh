#!/usr/bin/env bash
set -euo pipefail

# Run training in a detached tmux session that survives terminal close.
# Usage:
#   ./run_train_detached.sh start [train args...]
#   ./run_train_detached.sh stop
#   ./run_train_detached.sh status
#   ./run_train_detached.sh attach
# Optional env vars:
#   NPROC_PER_NODE=4
#   TORCHRUN_BIN=torchrun
#   MASTER_PORT=29501

SESSION_NAME="SCC"
LOG_FILE="train.log"
PID_FILE="train.pid"

start() {
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "Session '$SESSION_NAME' is already running."
    echo "Attach with: tmux attach -t $SESSION_NAME"
    exit 0
  fi

  local torchrun_bin="${TORCHRUN_BIN:-torchrun}"
  local nproc_per_node="${NPROC_PER_NODE:-3}"
  local master_port="${MASTER_PORT:-}"
  local include_nproc=1
  local arg

  if ! command -v "$torchrun_bin" >/dev/null 2>&1; then
    echo "Could not find '$torchrun_bin' in PATH."
    exit 1
  fi

  for arg in "$@"; do
    if [[ "$arg" == --nproc_per_node* ]]; then
      include_nproc=0
      break
    fi
  done

  local -a cmd_parts
  cmd_parts=("$torchrun_bin")
  if [[ $include_nproc -eq 1 ]]; then
    cmd_parts+=("--nproc_per_node=$nproc_per_node")
  fi
  if [[ -n "$master_port" ]]; then
    cmd_parts+=("--master_port=$master_port")
  fi
  cmd_parts+=("train_sr.py")
  cmd_parts+=("$@")

  local cmd
  printf -v cmd '%q ' "${cmd_parts[@]}"
  cmd+=" >> $(printf '%q' "$LOG_FILE") 2>&1"

  tmux new-session -d -s "$SESSION_NAME" "cd '$PWD' && echo \$\$ > '$PID_FILE' && CUDA_VISIBLE_DEVICES=0,1,2,3 $cmd"
  echo "Started detached training in tmux session '$SESSION_NAME'."
  echo "Command: $cmd"
  echo "Log: $PWD/$LOG_FILE"
  echo "Attach: tmux attach -t $SESSION_NAME"
}

stop() {
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    tmux kill-session -t "$SESSION_NAME"
    echo "Stopped session '$SESSION_NAME'."
  else
    echo "No running session named '$SESSION_NAME'."
  fi
}

status() {
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "Session '$SESSION_NAME' is running."
    tmux list-sessions | grep "^${SESSION_NAME}:" || true
    echo "Recent logs:"
    tail -n 20 "$LOG_FILE" 2>/dev/null || true
  else
    echo "Session '$SESSION_NAME' is not running."
  fi
}

attach() {
  tmux attach -t "$SESSION_NAME"
}

case "${1:-}" in
  start)
    shift
    start "$@"
    ;;
  stop)
    stop
    ;;
  status)
    status
    ;;
  attach)
    attach
    ;;
  *)
    echo "Usage: $0 {start|stop|status|attach} [train args...]"
    exit 1
    ;;
esac
