#!/usr/bin/env bash
# Launch the model server detached from the current shell.
#
# docker run -d already hands the container to the Docker daemon; setsid+nohup
# additionally detaches this launcher and records its output, so closing the
# SSH session cannot affect the server. The container uses
# --restart unless-stopped and survives reboots with the Docker daemon.
#
# Usage: start_background.sh [text|vision]
set -euo pipefail

MODE=${1:-text}
case "$MODE" in
  text|vision) ;;
  *) echo "usage: $0 [text|vision]" >&2; exit 2 ;;
esac

DIR=$(cd "$(dirname "$0")" && pwd)
LOG=${LOG:-$DIR/../server-start.log}

setsid nohup bash "$DIR/start_${MODE}.sh" >>"$LOG" 2>&1 < /dev/null &
echo "launcher detached (log: $LOG)"
