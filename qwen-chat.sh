#!/bin/sh
# Opens (if needed) the SSH tunnel Mac 127.0.0.1:11435 -> Debian 127.0.0.1:11434
# and starts the terminal chat. Usage: qwen [--check]
# Env overrides: LLM_EFFORT=off|low|high|xhigh, LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_SHOW_REASONING=0
set -e
REPO=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
HOST=${QWEN_SSH_HOST:-gpu-box}
if ! lsof -nP -iTCP:11435 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Abriendo túnel a $HOST..." >&2
  ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 -L 127.0.0.1:11435:127.0.0.1:11434 "$HOST"
fi
# The TUI needs prompt_toolkit; keep it in a repo-local venv (falls back to plain input).
PY="$REPO/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "Creando entorno .venv con prompt_toolkit..." >&2
  python3 -m venv "$REPO/.venv" && "$REPO/.venv/bin/pip" install -q prompt_toolkit || PY=python3
fi
exec "$PY" "$REPO/chat.py" "$@"
