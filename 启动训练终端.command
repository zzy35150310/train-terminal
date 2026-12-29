#!/bin/bash
# 双击启动训练终端（macOS）
cd "$(dirname "$0")" || exit 1
if [ -x /opt/homebrew/bin/python3 ]; then
  exec /opt/homebrew/bin/python3 train_terminal.py "$@"
fi
exec python3 train_terminal.py "$@"
