#!/usr/bin/env bash
# Run the puck training bundle on the school GPU PC over SSH (host alias "school" in ~/.ssh/config).
#
#   src/remote_train.sh push            copy data/train_bundle/ to school:~/goalie_train/ (only changed files)
#   src/remote_train.sh start [args]    start train.py in tmux session "goalie" (args go to train.py, e.g. --folds A --epochs 30)
#   src/remote_train.sh status          is it running + last lines of the log
#   src/remote_train.sh fetch           copy out/ back: weights -> models/school/, logs -> reports/school_train/
#   src/remote_train.sh clean           delete ~/goalie_train on the school PC (youth frames, runs, outputs)
#
# Footage rule: the bundle holds youth frames; train.py deletes them after training, and `clean` removes the rest.
set -euo pipefail

HOST=${SCHOOL_HOST:-school}
RDIR=goalie_train
PY='~/anaconda3/bin/python'
ROOT=$(cd "$(dirname "$0")/.." && pwd)

case "${1:-}" in
  push)
    rsync -a --delete --exclude out/ --exclude runs/ --exclude .DS_Store "$ROOT/data/train_bundle/" "$HOST:$RDIR/"
    ssh "$HOST" "du -sh $RDIR | cut -f1" | sed 's/^/pushed, remote size /'
    ;;
  start)
    shift
    if ssh "$HOST" "tmux has-session -t goalie 2>/dev/null"; then echo "already running (status / tmux kill-session -t goalie)"; exit 1; fi
    ssh "$HOST" "test -d $RDIR/data" || { echo "no data on the school PC: run push first"; exit 1; }
    ssh "$HOST" "cd $RDIR && tmux new-session -d -s goalie \"$PY train.py $* > train_console.log 2>&1\""
    echo "started on $HOST (tmux session goalie)"
    ;;
  status)
    ssh "$HOST" "tmux has-session -t goalie 2>/dev/null && echo RUNNING || echo 'not running'; \
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; \
      tail -c 2000 $RDIR/train_console.log 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -4; \
      cat $RDIR/out/summary.txt 2>/dev/null"
    ;;
  fetch)
    mkdir -p "$ROOT/models/school" "$ROOT/reports/school_train"
    rsync -a "$HOST:$RDIR/out/*.pt" "$ROOT/models/school/"
    rsync -a --exclude '*.pt' "$HOST:$RDIR/out/" "$ROOT/reports/school_train/"
    ls -l "$ROOT/models/school"
    ;;
  clean)
    ssh "$HOST" "tmux kill-session -t goalie 2>/dev/null; rm -rf $RDIR && echo 'removed ~/$RDIR'"
    ;;
  *)
    sed -n '2,10p' "$0"; exit 1
    ;;
esac
